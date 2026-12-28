"""The rows behind a finding: which ones they are, and a few of them for the report."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real
from typing import Any, Callable, Dict, NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd
from pandas.api import types as pt

from ..calc.kinds import NUM
from ..calc.values import categories, numbers, shown
from ..data import Dataset
from ..wording import clip, numbered, plural
from . import blocks as B

MOST_LABELS = 5_000  # in a report; ``CheckResult.rows`` has all of them
MOST_COLUMNS = 8


@dataclass
class Rows:
    """Rows of the current data, and how to pick a few of them for a table.

    hit:    True for each of them, with one value for every row of the data
    cells:  {column: the same for the values of that column}, to mark them in the table
    first:  columns to show first
    hidden: columns to leave out, because ``beside`` has them
    beside: {title: one value for every row}, or a function of positions that returns the values
    order:  positions of the rows to show, best first
    limit:  how many to show, 0 for none
    """

    hit: Any
    cells: Dict[Any, np.ndarray] = field(default_factory=dict)
    first: Sequence = ()
    hidden: Sequence = ()
    beside: dict = field(default_factory=dict)
    order: Optional[np.ndarray] = None
    limit: int = 5

    def __post_init__(self):
        self.hit = np.asarray(self.hit, dtype=bool)

    @classmethod
    def with_cells(cls, size: int, cells: dict, **settings) -> Rows:
        """The rows where any of these columns has a marked value. ``size`` is that of the data."""
        hit = np.zeros(size, dtype=bool)
        for here in cells.values():
            hit |= here
        return cls(hit, cells, **settings)


def marked(places, size: int) -> np.ndarray:
    """True at the given positions."""
    out = np.zeros(size, dtype=bool)
    out[np.asarray(places, dtype=int)] = True
    return out


def spread_out(values, places, size: int) -> np.ndarray:
    """One value for every row of the data, from the values at some positions."""
    out = np.full(size, None, dtype=object)
    out[places] = values
    return out


def row_names(index: pd.Index, places) -> list:
    """What to call the rows at these positions."""
    return [str(label) for label in _labels(index, places)]


def _labels(index: pd.Index, places) -> list:
    """The index labels of some rows, or their positions when labels repeat."""
    if not _has_names(index):
        return [int(p) for p in places]
    labels = index[np.asarray(places, dtype=int)]
    if isinstance(index, pd.DatetimeIndex):  # without the time when all are at midnight
        labels = labels.astype(str)
    plain = (v.item() if isinstance(v, np.generic) else v for v in labels)
    return [v if isinstance(v, (str, int, float)) else str(v) for v in plain]


def _has_names(index: pd.Index) -> bool:
    return index.nlevels == 1 and index.is_unique


class Taken(NamedTuple):
    """A few rows of the data, as they stand in a table."""

    columns: list  # (title, format)
    rows: list
    flags: list  # the places of the marked cells in each row
    labels: list  # what all of the rows are called, or the first of very many
    total: int
    note: str  # how many of them these are


def take(ds: Dataset, rows: Rows, say: Callable = str) -> Taken:
    """The best rows to show. ``say`` is applied to the titles of ``rows.beside``."""
    df, total = ds.df, int(rows.hit.sum())
    places = _to_show(rows)
    columns, known = _columns_to_show(ds, rows, places)
    names = row_names(df.index, places)
    beside = [
        _aligned(values(places) if callable(values) else np.asarray(values)[places])
        for values in rows.beside.values()
    ]
    shown = [[_raw(v) for v in df[c].iloc[places].astype(object)] for c in columns]
    table = [
        [name, *(cells[i] for _, cells in beside), *(cells[i] for cells in shown)]
        for i, name in enumerate(names)
    ]
    start = 1 + len(beside)
    flags = [
        [start + k for k, c in enumerate(columns) if c in rows.cells and rows.cells[c][p]]
        for p in places
    ]
    heads = [["Row", "str"], *([say(t), kind] for t, (kind, _) in zip(rows.beside, beside))]
    heads += [[str(c), "num" if _is_number(df[c]) else "str"] for c in columns]
    labels = _labels(df.index, np.flatnonzero(rows.hit)[:MOST_LABELS])
    named = _has_names(df.index)
    note = _how_many(len(places), total, len(columns), known, named)
    return Taken(heads, table, flags, labels, total, note)


def as_table(taken: Taken, title: str, note: str = "") -> dict:
    """The block that shows them."""
    *parts, how_many = taken
    return B.rows(title, *parts, f"{how_many} {note}".strip())


def without_examples(blocks: list) -> list:
    """The blocks that hold no rows of the data."""
    kept = []
    for b in blocks:
        if b["type"] == "tabs":
            views = [{**v, "blocks": without_examples(v["blocks"])} for v in b["items"]]
            b = {**b, "items": [v for v in views if v["blocks"]]}
        if b["type"] != "rows" and (b["type"] != "tabs" or b["items"]):
            kept.append(b)
    return kept


def pairs_to_draw(sides: dict, kinds: dict, rows: int = 300, seed: int = 0) -> dict:
    """Some random rows of the columns, so that a page can draw any two against each other.

    sides: {"current": table}, and "reference" when there is one
    """
    out: dict = {"kinds": {str(c): "num" if k == NUM else "cat" for c, k in kinds.items()}}
    names: dict = {}
    for side, df in sides.items():
        if len(df) > rows:
            df, out["rows"] = df.sample(rows, random_state=seed), rows
        out[side] = {str(c): _as_drawn(df[c], kinds[c]) for c in df.columns}
        for c in (c for c in df.columns if kinds[c] != NUM):
            names.setdefault(str(c), {}).update(dict.fromkeys(out[side][str(c)]))
    for c, every in names.items():  # a gap has the same name on both
        called = dict(zip(every, numbered([_short(name) for name in shown([*every])])))
        for side in sides:
            out[side][c] = [called[v] for v in out[side][c]]
    return out


def _short(name: str, most: int = 60) -> str:
    """A page has one of these for each row, and a text can have thousands of letters."""
    return name if len(name) <= most else clip(name, most)


def _as_drawn(s: pd.Series, kind: str) -> list:
    """A ten-thousandth of the range is more than a chart can show."""
    if kind != NUM:
        return list(categories(s))
    v = numbers(s)
    known = v[np.isfinite(v)]
    spread = float(np.ptp(known)) if len(known) else 0.0
    if 0 < spread < math.inf:
        v = np.round(v, min(300, 4 - math.floor(math.log10(spread))))
    return [None if np.isnan(x) else float(x) for x in v]


# ---- what to show ----


def _to_show(rows: Rows) -> np.ndarray:
    """Positions of a few rows: the best first, or some from each marked column."""
    if rows.order is not None:
        order = np.asarray(rows.order, dtype=int)
        return order[rows.hit[order]][: rows.limit]
    if not rows.cells:
        return np.flatnonzero(rows.hit)[: rows.limit]
    queues = [np.flatnonzero(rows.cells[c])[: rows.limit] for c in _most_marked(rows)]
    turns = (q[k] for k in range(rows.limit) for q in queues if k < len(q))
    return np.sort(np.array(list(dict.fromkeys(turns))[: rows.limit], dtype=int))


def _most_marked(rows: Rows) -> list:
    return sorted(rows.cells, key=lambda c: -int(rows.cells[c].sum()))


def _columns_to_show(ds: Dataset, rows: Rows, places: np.ndarray) -> tuple:
    """(the columns with the reason for the finding, then others, how many there are in all)."""
    label = [] if ds.label is None else [ds.label]
    reasons = [c for c in _most_marked(rows) if rows.cells[c][places].any()]
    wanted = dict.fromkeys([*rows.first, *reasons, *rows.cells, *label, *ds.features])
    known = [c for c in wanted if c in ds.df.columns and c not in rows.hidden]
    return known[: max(MOST_COLUMNS, len(reasons))], len(known)


def _how_many(shown: int, total: int, columns: int, known: int, named: bool) -> str:
    some = [f"{shown} of {plural(total, 'row')}"] if shown < total else []
    some += [f"{columns} of {plural(known, 'column')}"] if columns < known else []
    parts = [f"Showing {' and '.join(some)}."] if some else []
    if not named:
        parts.append("Rows are numbered from 0, because the index has repeats.")
    return " ".join(parts)


def _is_gap(v) -> bool:
    return pt.is_scalar(v) and pd.isna(v)


def _is_number(s: pd.Series) -> bool:
    return pt.is_numeric_dtype(s) and not pt.is_bool_dtype(s)


def _aligned(values) -> tuple:
    """(kind, texts) for a column beside the data. Numbers get the decimals that make four digits,
    the same for all of them."""
    there = [v for v in values if not _is_gap(v)]
    if not there or any(isinstance(v, bool) or not isinstance(v, Real) for v in there):
        return "str", ["" if isinstance(v, str) and not v else _raw(v) for v in values]
    most = max(abs(v) for v in there)
    if not 1e-4 < most < 1e15 or all(v == round(v) for v in there):
        return "num", [_raw(v) for v in values]
    decimals = max(0, 3 - math.floor(math.log10(most)))
    return "num", [None if _is_gap(v) else f"{v:.{decimals}f}" for v in values]


def _raw(v) -> Any:
    """A value as the data holds it, cut when it is long. None for a gap."""
    if _is_gap(v):
        return None
    if isinstance(v, (float, np.floating)):
        if not math.isfinite(v) or 0 < abs(v) < 1e-4 or abs(v) >= 1e15:
            return f"{v:g}"
        return f"{v:.0f}" if v == round(v) else f"{v:.6g}" if abs(v) < 1e6 else f"{v:.2f}"
    text = str(v)
    text = text if len(text) <= 60 else text[:57] + "..."
    clear = text and text == " ".join(text.split())
    return text if clear else repr(text)  # nothing at all, or spaces that you can't see

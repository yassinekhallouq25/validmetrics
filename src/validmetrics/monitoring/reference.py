"""What every batch is compared with, saved beside the model.

A model and the data it was trained on belong together. Keeping a sample of that data, what the
model said about it, and what the model relies on in one file means that nobody has to find the
right training data again, or can take the wrong one.
"""

from __future__ import annotations

import gzip
import json
import warnings
from datetime import date
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..calc.dates import from_iso
from ..checks import FeatureImportance
from ..core import SKIP, Check
from ..data import Context, Dataset
from ..data.mixups import as_threshold
from ..snippets import source
from ..suites import Suite, monitoring_suite
from ..version import __version__
from .usual import moving, settings_of, usual_moves

SCHEMA = 1
ROWS = 10_000
PREDICTION, PROBA = "prediction", "proba"  # the columns for what the model said
ROLES = ("label", "datetime", "index", "prediction", "proba", "task", "name", "trained_on")
ASK = (
    "Did the model learn from these rows? Say so with vm.Dataset(..., trained_on=True), or with "
    "--trained-on yes on the command line, and False or no if it never saw them. Without an "
    "answer, the checks have to guess, and a drop in quality can be a warning where it should be "
    "an alert"
)
KINDS = ("cat_features", "text_features")


class Reference:
    """A sample of the training data, with what the model said and what it relies on.

    dataset:    the sample
    ignored:    columns of your table that are no feature and have no role
    importance: {feature: its part of what the model relies on}, together 1. Empty without a model
    usual:      {check: {metric: (low, high)}}, how far normal batches go. Empty without ``every``
    learned:    {check: its settings}, for which ``usual`` holds
    """

    def __init__(
        self,
        data,
        model: Any = None,
        *,
        every: Optional[str] = None,
        suite: Optional[Suite] = None,
        rows: Optional[int] = ROWS,
        positive=None,
        threshold: Optional[float] = None,
        seed: int = 0,
    ):
        """data:      a ``Dataset``, or a table
        model:     the model, to keep what it says about these rows. Then a batch with stored
                   predictions needs no model any more
        every:     how often a batch comes, such as "7D". Then each week of these data is checked
                   against all others, to learn how much a normal week differs. Needs dates
        suite:     the checks for the batches, if not ``monitoring_suite()``. With ``every``, how
                   much a normal batch differs is learned for these, with your settings
        rows:      how many random rows to keep, None for all. They are real rows of your data
        positive, threshold: as in ``Suite.run``. Every batch is judged with them
        """
        data = data if isinstance(data, Dataset) else Dataset(data)
        self.rows, self.positive, self.threshold = len(data), positive, as_threshold(threshold)
        if rows is not None and len(data) > rows:
            picked = pd.Series(range(len(data))).sample(rows, random_state=seed)
            data = data.rows(np.sort(picked))
        roles = [c for _, c in data._roles()]
        keep = [c for c in data.df.columns if c in roles or c in data.features]
        self.ignored = [c for c in data.df.columns if c not in keep]
        tables = (df[keep].reset_index(drop=True) for df in (data.df, data.given))
        self.dataset = data.with_df(*tables)
        self.dataset.name = data.name
        self.importance: dict = {}
        if model is not None:
            context = Context(self.dataset, None, model, seed, positive, threshold)
            self.importance = _importance(context)
            if context.task == "classification" and len(context.classes) == 2:
                self.positive = context.classes[1]  # the class that ``proba`` is about
            if data.prediction is None and data.proba is None:
                self.dataset = _with_answers(context)
        # Later nobody is there to answer, and a drop would only be a warning.
        if self._can_be_known_by_heart():
            warnings.warn(ASK, stacklevel=2)
        self.usual: dict = {}
        self.learned: dict = {}
        if every is not None:
            checks = (suite or monitoring_suite()).checks
            self.usual = usual_moves(self, every, checks)
            self.learned = _settings(checks) if self.usual else {}

    def _can_be_known_by_heart(self) -> bool:
        """Whether quality will be compared with these rows, and nobody said if they are fair."""
        ds = self.dataset
        answered = ds.prediction is not None or ds.proba is not None
        return ds.trained_on is None and ds.label is not None and answered

    def __repr__(self) -> str:
        return f"Reference({len(self.dataset):,} of {self.rows:,} rows, {self.dataset!r})"

    # ---- a batch like this one ----

    def like(self, batch) -> Dataset:
        """A new table, with the same roles for its columns. A role whose column isn't there yet,
        such as a label that comes weeks later, is left out."""
        if isinstance(batch, Dataset):
            return batch
        ours, there = self.dataset, set(batch.columns)
        roles = {r: getattr(ours, r) for r in ("label", "datetime", "index", "prediction")}
        roles = {r: c if c in there else None for r, c in roles.items()}
        proba = ours.proba if set(ours.proba_columns) <= there else None
        known = [c for c in ours.features if c in there]
        others = {*ours.df.columns, *self.ignored}  # these are no features here either
        out = Dataset(
            batch,
            **roles,
            proba=proba,
            features=[*known, *(c for c in batch.columns if c not in others)],
            **{k: [c for c in getattr(ours, k) if c in there] for k in KINDS},
            task=ours.task,
        )
        out.inputs = known  # a model wants the columns that it knows, in the same order
        return out

    def usual_for(self, check: Check) -> dict:
        """How far normal batches go in this check, when that was learned with its settings."""
        same = self.learned.get(check.key) == settings_of(check)
        return self.usual.get(check.key, {}) if same else {}

    # ---- as a file ----

    def save(self, path) -> Path:
        """Write all of it to one file. It holds rows of your data, so treat it like them."""
        ds = self.dataset
        proba = list(ds.proba.items()) if isinstance(ds.proba, dict) else ds.proba
        content = {
            "schema_version": SCHEMA,
            "version": __version__,
            "rows": self.rows,
            "positive": _plain(self.positive),
            "threshold": self.threshold,
            "importance": list(self.importance.items()),
            "usual": self.usual,
            "learned": self.learned,
            "roles": {**{r: getattr(ds, r) for r in ROLES}, "proba": proba},
            "features": ds.features,
            "ignored": self.ignored,
            **{k: getattr(ds, k) for k in KINDS},
            "columns": [_packed(c, ds.df[c]) for c in ds.df.columns],
        }
        text = json.dumps(content, ensure_ascii=False, default=_plain)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
        return path

    @classmethod
    def load(cls, path) -> Reference:
        """Read what ``save`` wrote."""
        try:
            content = json.loads(gzip.decompress(Path(path).read_bytes()).decode("utf-8"))
            newer = content["schema_version"] > SCHEMA
        except (gzip.BadGzipFile, EOFError, UnicodeDecodeError, ValueError, KeyError, TypeError):
            raise ValueError(f"{path} is no saved reference") from None
        if newer:
            raise ValueError(f"{path} was written by a newer validmetrics, {content['version']}")
        roles, out = content["roles"], cls.__new__(cls)
        if isinstance(roles["proba"], list) and any(isinstance(p, list) for p in roles["proba"]):
            roles["proba"] = dict(map(tuple, roles["proba"]))
        df = pd.DataFrame(dict(map(_unpacked, content["columns"])))
        kinds = {k: content[k] for k in KINDS}
        out.dataset = Dataset(df, features=content["features"], **kinds, **roles)
        out.importance = dict(map(tuple, content["importance"]))
        out.ignored = content["ignored"]
        kept = content.get("usual", {})  # not there before 0.14.1
        out.usual = {k: {m: tuple(ends) for m, ends in v.items()} for k, v in kept.items()}
        # Before 0.14.2, it was always learned with these.
        out.learned = content.get("learned", _settings(monitoring_suite().checks) if kept else {})
        out.rows, out.positive = content["rows"], content["positive"]
        out.threshold = content["threshold"]
        return out


def _settings(checks: list) -> dict:
    return {key: settings_of(c) for key, c in moving(checks).items()}


# ---- what the model does with these rows ----


def _importance(context: Context) -> dict:
    """The part of each feature in what the model relies on. Two that repeat each other share it."""
    found = FeatureImportance().evaluate(context)
    if found.status == SKIP or "features" not in found.data:
        return {}
    used = {str(f.name): f.lost / (1 + len(f.twins)) for f in found.data["features"] if f.is_used}
    total = sum(used.values())
    return {name: lost / total for name, lost in used.items()} if total > 0 else {}


def _with_answers(context: Context) -> Dataset:
    """The dataset with more columns: the prediction, and the probabilities."""
    ds, (said, proba) = context.current, context.predictions.raw()
    out, columns = ds.with_df(ds.df), {PREDICTION: said}
    out.prediction = PREDICTION
    told = context.predictions.rebuilt().any()  # a report can still tell how they came
    if proba is not None and len(context.classes) == 2 and not told:
        columns[PROBA], out.proba = proba[:, 1], PROBA
    elif proba is not None:
        given = context.predictions.as_given().columns()  # in their types, which matter later
        out.proba = {c: f"{PROBA}_{c}" for c in context.classes}
        columns.update({f"{PROBA}_{c}": p for c, p in zip(context.classes, given)})
    taken = [c for c in columns if c in ds.df.columns]
    if taken:
        raise ValueError(
            f"The data has a column {source(taken[0])} already, which is where the answers of the "
            "model go. Rename it, or say what it is with prediction= or proba="
        )
    return out.with_df(ds.df.assign(**columns))


# ---- a column as JSON, and back ----


def _plain(v: Any) -> Any:
    """A value that JSON knows."""
    if isinstance(v, np.generic):
        v = v.item()
    if v is None or isinstance(v, (str, bool, int, float)):
        return v
    if isinstance(v, (pd.Timestamp, date)):
        return v.isoformat()
    raise ValueError(f"A reference can't keep {v!r}. Leave its column out of the features")


def _packed(name, s: pd.Series) -> dict:
    kind = {"type": str(s.dtype)}
    if isinstance(s.dtype, pd.CategoricalDtype):
        kind = {"type": "category", "of": str(s.dtype.categories.dtype)}
    try:
        values = [None if gap else _plain(v) for v, gap in zip(s.astype(object), s.isna())]
    except ValueError as e:
        raise ValueError(f"{e}: {source(name)}") from None
    return {"name": _plain(name), **kind, "values": values}


def _unpacked(column: dict) -> tuple:
    s, kind = pd.Series(column["values"], dtype=object), column["type"]
    if kind == "category":
        return column["name"], _typed(s, column.get("of", "object")).astype("category")
    return column["name"], _typed(s, kind)


def _typed(s: pd.Series, kind: str) -> pd.Series:
    """The values in the type that they had, as far as this pandas knows it."""
    if kind.startswith("datetime64"):
        return from_iso(s).dt.tz_convert(kind.partition(", ")[2].rstrip("]") or None)
    s = s.where(s.notna(), np.nan)
    if kind == "str" and pd.__version__[:2] in ("1.", "2."):
        return s  # to these, it means to write everything as text, a gap too
    try:
        return s if kind == "object" else s.astype(kind)
    except (ImportError, TypeError):  # such as one of Arrow, where that is not installed
        return s

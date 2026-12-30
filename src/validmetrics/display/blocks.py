"""Display blocks. Each one is a plain dict that the report script draws."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from ..calc.damage import mended
from ..snippets import source
from ..wording import Names


def clean(obj: Any) -> Any:
    """Make a value safe for strict JSON: no NaN, no numpy types, no half characters."""
    if isinstance(obj, str):
        return mended(obj)
    if isinstance(obj, dict):
        return {mended(str(k)): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [clean(v) for v in obj.tolist()]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    return None if obj is None else mended(str(obj))


# The parts of a block that a check wrote. The others come from your data.
_TEXTS = ("title", "note", "caption", "body", "line_label")
_AXES = ("x_title", "y_title", "row_title", "col_title")


def reworded(block: dict, names: Names) -> dict:
    """The block with the names of the datasets in its texts, but not in values of your data."""
    out = {k: names(v) if k in (*_TEXTS, *_AXES) and v else v for k, v in block.items()}
    if block["type"] in ("line", "points"):
        out["series"] = [{"name": names.of(s["role"]), **s} for s in block["series"]]
    elif block["type"] == "table":
        out["columns"] = [[names(str(name)), fmt] for name, fmt in block["columns"]]
    elif block["type"] == "beside":
        out["items"] = [reworded(b, names) for b in block["items"]]
    elif block["type"] == "tabs":
        out["items"] = [
            {**view, "blocks": [reworded(b, names) for b in view["blocks"]]}
            for view in block["items"]
        ]
    return out


def item(label: str, value, **extra) -> dict:
    """One entry of ``stats`` or ``bars``. Extras that are None are left out."""
    return {"label": label, "value": value, **{k: v for k, v in extra.items() if v is not None}}


def stats(items: list) -> dict:
    """Headline numbers. Items: label, value, fmt, and optionally ref and error."""
    return {"type": "stats", "items": items}


def bars(
    title: str,
    items: list,
    fmt: str = "num",
    line: Optional[float] = None,
    line_label: str = "",
    legend: bool = False,
    note: str = "",
    features: bool = False,
    names: Optional[list] = None,
) -> dict:
    """Horizontal bars. Items: label, value, and optionally ref, flag, and low/high for an interval.

    With ``features``, labels are feature names and link to their pages. ``names`` is what value and
    ref are called, when they are not those of the current data and the reference.
    """
    return {
        "type": "bars",
        "title": title,
        "items": items,
        "fmt": fmt,
        "line": line,
        "line_label": line_label,
        "legend": legend,
        "note": note,
        "features": features,
        **({"names": names} if names else {}),
    }


def dist(title: str, data: dict, note: str = "") -> dict:
    """One distribution, current against reference (see ``calc.counts.histogram``)."""
    return {"type": "dist", "title": title, "data": data, "note": note}


def explorer(title: str, items: list, note: str = "") -> dict:
    """A ranked list of features; picking one shows its distribution."""
    return {"type": "explorer", "title": title, "items": items, "note": note}


def matrix(
    title: str,
    rows: list,
    cols: list,
    values,
    scale: str = "seq",
    fmt: str = "num",
    row_title: str = "",
    col_title: str = "",
    labels=None,
    top: float = 1.0,
    marks: list = (),
    details: Optional[list] = None,
    pairs: Optional[dict] = None,
    note: str = "",
) -> dict:
    """Colored grid. Scale 'seq' runs from pale to blue, and 'div' has two colors around zero.

    top:     the value that gets the full color
    labels:  numbers of rows
    marks:   places [row, column] of cells to outline
    details: a text for every cell, instead of its value, for who points at it
    pairs:   what ``examples.pairs_to_draw`` returns. Picking a cell then shows its two features
             against each other
    """
    return {
        "type": "matrix",
        "title": title,
        "rows": rows,
        "cols": cols,
        "values": values,
        "scale": scale,
        "fmt": fmt,
        "row_title": row_title,
        "col_title": col_title,
        "labels": labels,
        "top": top,
        "marks": [[int(i), int(j)] for i, j in marks],
        "details": details,
        "pairs": pairs,
        "note": note,
    }


def points(
    title: str,
    series: list,
    x_title: str = "",
    y_title: str = "",
    diagonal: bool = False,
    note: str = "",
) -> dict:
    """One dot per row. Series as in ``line``, and with ``line`` when it is drawn as a line over the
    dots."""
    return {
        "type": "points",
        "title": title,
        "series": series,
        "x_title": x_title,
        "y_title": y_title,
        "diagonal": diagonal,
        "note": note,
    }


def line(
    title: str,
    series: list,
    x_title: str = "",
    y_title: str = "",
    x_fmt: str = "num",
    y_fmt: str = "num",
    diagonal: bool = False,
    x_labels: Optional[list] = None,
    y_range=None,
) -> dict:
    """Series: role ('current' or 'reference'), points [[x, y], ...], and a name if it is not that
    of the dataset."""
    return {
        "type": "line",
        "title": title,
        "series": series,
        "x_title": x_title,
        "y_title": y_title,
        "x_fmt": x_fmt,
        "y_fmt": y_fmt,
        "diagonal": diagonal,
        "x_labels": x_labels,
        "y_range": y_range,
    }


def threshold(title: str, positive: str, negative: str, curve: list, start: float = 0.5) -> dict:
    """Decision-threshold explorer. Curve rows: [threshold, tp, fp, fn, tn], in increasing order."""
    return {
        "type": "threshold",
        "title": title,
        "positive": positive,
        "negative": negative,
        "curve": curve,
        "start": start,
    }


def table(title: str, columns: list, rows: list, note: str = "", limit: int = 50) -> dict:
    """Columns are (name, fmt) pairs. Formats: str, num, int, pct, score (three decimals), and
    feature for a linked name."""
    if len(rows) > limit:
        note = (note + " " if note else "") + f"Showing the first {limit} of {len(rows)} rows."
    return {
        "type": "table",
        "title": title,
        "columns": [list(c) for c in columns],
        "rows": rows[:limit],
        "note": note,
    }


def rows(
    title: str, columns: list, rows: list, flags: list, labels: list, total: int, note: str = ""
) -> dict:
    """Rows of the data. ``examples.as_table`` makes this block.

    flags:  the places of the cells to mark in each row
    labels: what all of the rows are called, or the first of very many, to copy them
    note:   stands right below the table
    """
    return {
        "type": "rows",
        "title": title,
        "columns": columns,
        "rows": rows,
        "flags": flags,
        "labels": source(labels),  # as text, because a browser rounds long numbers
        "listed": len(labels),
        "called": "label" if any(isinstance(v, str) for v in labels) else "number",
        "total": total,
        "caption": note,
        "code": "",  # how to get all of them, filled in when the check has run
    }


def beside(title: str, items: list, legend: bool = False, note: str = "") -> dict:
    """Blocks next to each other, or below each other where there is no room."""
    return {"type": "beside", "title": title, "items": items, "legend": legend, "note": note}


def tabs(title: str, items: list) -> dict:
    """Pick one of several views. Items: name, blocks."""
    return {"type": "tabs", "title": title, "items": items}


def text(body: str) -> dict:
    return {"type": "text", "body": body}

"""Python code that a report offers to copy."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from typing import Any


def source(v: Any) -> str:
    """A value as you would write it in Python: "age", 0.1, ["a", "b"]."""
    if isinstance(v, list):
        return f"[{', '.join(map(source, v))}]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{source(k)}: {source(x)}" for k, x in v.items()) + "}"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, datetime):
        return _date(v)
    v = v.item() if hasattr(v, "item") else v  # numpy
    if isinstance(v, float) and not math.isfinite(v):
        return f'float("{v}")'
    return repr(int(v)) if isinstance(v, float) and v.is_integer() and abs(v) < 1e15 else repr(v)


def _date(v: datetime) -> str:
    """Such as pd.Timestamp("1970-01-01", tz="Europe/Paris")."""
    zone = str(v.tzinfo or "")
    named = re.fullmatch(r"[A-Za-z]+(/\w+)*", zone)  # and not only an offset, such as +01:00
    when = str(v.replace(tzinfo=None) if named else v).removesuffix(" 00:00:00")
    return f'pd.Timestamp("{when}"{f", tz={zone!r}" if named else ""})'.replace("'", '"')


def replacing(changes: dict, by: str = "", most: int = 6) -> str:
    """Code that replaces values, one line per column.

    changes: {column: list of values}, or {column: {value: its replacement}} without ``by``
    """
    end = f", {by}" if by else ""
    lines = [
        f"df[{source(c)}] = df[{source(c)}].replace({source(values)}{end})"
        for c, values in changes.items()
    ]
    more = [f"# and {len(lines) - most} more columns"] if len(lines) > most else []
    return "\n".join([*lines[:most], *more])


def dropping(names: list) -> str:
    """Code that drops columns."""
    return f"df = df.drop(columns={source(names)})" if names else ""

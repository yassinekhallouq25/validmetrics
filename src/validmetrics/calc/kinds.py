"""How a column should be treated: as numbers, categories, free text or dates."""

from __future__ import annotations

import pandas as pd
from pandas.api import types as pt

from .dates import holds_dates, holds_days
from .values import strings

NUM, CAT, TEXT, DATE = "num", "cat", "text", "date"
KIND_WORDS = {NUM: "number", CAT: "category", TEXT: "text", DATE: "date"}


def infer_kind(s: pd.Series) -> str:
    """How a column should be treated: num, cat, text or date."""
    if pt.is_datetime64_any_dtype(s):
        return DATE
    if pt.is_bool_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype):
        return CAT
    if holds_days(s):
        return DATE
    if pt.is_numeric_dtype(s):
        return CAT if s.nunique(dropna=True) <= 2 else NUM
    if holds_dates(s):  # a CSV file leaves them as strings
        return DATE
    sample = strings(s.dropna().head(2000))
    if len(sample) and sample.str.len().mean() > 40 and sample.nunique() > 0.5 * len(sample):
        return TEXT
    return CAT

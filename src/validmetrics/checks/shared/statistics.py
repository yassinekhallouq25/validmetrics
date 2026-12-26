"""Numbers about every column, on one side or on both."""

from __future__ import annotations

from ...calc.describe import quantile_name
from ...core import Check


class StatisticsCheck(Check):
    """Numbers about every column, each a metric such as ``mean.price`` or ``q95.price``."""

    labels = {
        "missing": ("Missing share", "pct"),
        "unique": ("Distinct values", "int"),
        "mean": ("Mean", "num"),
        "std": ("Spread", "num"),
        "min": ("Lowest", "num"),
        "max": ("Highest", "num"),
        "sum": ("Sum", "num"),
        "median": ("Median", "num"),
        "unique_share": ("Share of values that are distinct", "pct"),
        "top_share": ("Share of the most common value", "pct"),
    }

    def __init__(self, quantiles=(0.05, 0.25, 0.75, 0.95)):
        super().__init__()
        self.quantiles = tuple(quantiles)
        names = {quantile_name(q): (f"Quantile {q:g}", "num") for q in self.quantiles}
        self.labels = {**self.labels, **names}

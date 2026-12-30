"""Limits drawn as bars, and the numbers of the overview."""

from __future__ import annotations

from ..core import FAIL, PASS, SKIP, WARN, CheckResult, ConditionResult
from ..wording import Names, fmt_value

# The numbers that stand for an area in the overview, and how the sentence goes on after each.
FIGURES = {
    "BatchSize": {"share_of_usual": "of the usual number of rows"},
    "MissingValues": {"max_missing": "of values are missing in the worst column"},
    "DuplicateRows": {"duplicate_share": "of rows repeat an earlier one"},
    "Outliers": {"max_outlier_share": "of values are extreme in the worst column"},
    "ClassBalance": {"smallest_share": "of rows are in the smallest class"},
    "RowOverlap": {"overlap_share": "of rows are also in the reference"},
    "DateOverlap": {"earlier_share": "of rows are from before the reference ends"},
    "FeatureDrift": {
        "drifted_importance": "of what the model relies on drifted",
        "drifted_share": "of features drifted",
    },
    "MultivariateDrift": {"domain_auc": "AUC for telling the datasets apart"},
    "NewMissingValues": {"max_rise": "more missing values in the worst column"},
    "NewCategories": {"new_category_share": "of values are new in the worst column"},
    "OutOfRange": {"max_outside_share": "of values are out of range, beyond chance"},
    "ClassificationQuality": {"f1": "F1 (macro)", "roc_auc": "ROC AUC"},
    "RegressionQuality": {"rmse": "RMSE", "r2": "R²"},
    "BaselineComparison": {"certainty": "sure that it beats a simple model"},
}


def zones(conditions: list, low: float, high: float) -> list:
    """Split a range into stretches by the verdict a value there would get."""
    limits = {x for c in conditions for x in (c.low, c.high) if x is not None}
    cuts = [low, *sorted(x for x in limits if low < x < high), high]
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        mid = (a + b) / 2
        bad = {
            c.severity
            for c in conditions
            if c.low is not None and mid < c.low or c.high is not None and mid > c.high
        }
        status = FAIL if FAIL in bad else WARN if WARN in bad else PASS
        out.append({"from": a, "to": b, "status": status})
    return out


def gauges(result: CheckResult) -> list:
    """One entry per judged metric, with what a drawing of its limits needs."""
    by_metric: dict = {}
    for c in result.conditions:
        by_metric.setdefault(c.metric, []).append(c)
    return [
        _gauge(metric, group, result.metrics.get(f"reference_{metric}"))
        for metric, group in by_metric.items()
    ]


def _gauge(metric: str, group: list, ref) -> dict:
    group = sorted(group, key=lambda c: c.severity != WARN)  # a value reaches those limits first
    v, fmt = group[0].value, group[0].fmt
    found = {c.status for c in group}
    status = next(s for s in (FAIL, WARN, SKIP, PASS) if s in found)
    entry = {
        "metric": metric,
        "label": group[0].label,
        "value": v,
        "fmt": fmt,
        "status": status,
        "limits": list(dict.fromkeys(map(_said, group))),
        "limit": next(_said(c) for c in group if c.status == status),  # the one that decided
    }
    limits = [x for c in group for x in (c.low, c.high) if x is not None]
    if any(limits) and isinstance(v, (int, float)):
        marks = [v, *limits, *([ref] if isinstance(ref, (int, float)) else [])]
        low, high = _room_around(min(marks), max(marks), fmt)
        entry.update(low=low, high=high, ref=ref, zones=zones(group, low, high))
    return entry


def _said(c: ConditionResult) -> str:
    """The limit in words, and why it could not be tested, or why there is no value."""
    if c.status != SKIP:
        return f"{c.text}, and {c.why}" if c.why else c.text
    return ". ".join(filter(None, [c.text, c.why and f"Not tested, because {c.why}"]))


def _room_around(lo: float, hi: float, fmt: str) -> tuple:
    """Where the bar starts and ends. It starts at zero when the values are not far from it."""
    room = 0.3 * (hi - lo or abs(hi) or 1.0)
    if 0 <= lo < 0.6 * hi:
        low = 0.0
    else:
        low = max(0.0, lo - room) if lo >= 0 else lo - room
    high = hi + room
    return low, min(1.0, high) if fmt == "pct" and hi <= 1 else high


def figures(check_id: str, metrics: dict, labels: dict, judged: list, names: Names) -> list:
    """Numbers for the overview: number, words after it, the same number for the reference, limit.

    judged: what ``gauges`` returned for the check.
    """
    limits, out = {g["metric"]: g["limit"] for g in judged}, []
    for name, words in FIGURES.get(check_id, {}).items():
        if metrics.get(name) is not None:
            fmt, ref = labels[name][1], metrics.get(f"reference_{name}")
            old = None if ref is None else fmt_value(ref, fmt)
            out.append([fmt_value(metrics[name], fmt), names(words), old, limits.get(name)])
    return out

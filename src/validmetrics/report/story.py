"""What to read first and why, from which checks found a problem together."""

from __future__ import annotations

import math
from collections import Counter
from itertools import permutations
from typing import NamedTuple, Optional

from ..checks.model.base import counts_rows
from ..core import (
    FAIL,
    INFO,
    PASS,
    SKIP,
    WARN,
    CheckResult,
    ConditionResult,
    Op,
    no_worse_than_reference,
)
from ..data.predictions import NEARLY_ALL
from ..wording import fmt_value, listed, plural, says, small


class _Score(NamedTuple):
    """The number that tells how good a model is."""

    metric: str
    more_is_better: bool
    tolerance: float  # so much worse than on the reference is fine, as in the limits of the check


# The checks on the quality of a model.
QUALITY = {
    "ClassificationQuality": _Score("f1", True, 0.05),
    "RegressionQuality": _Score("rmse", False, 0.1),
    "MultilabelQuality": _Score("f1", True, 0.05),
}


def story(results: list, pages: dict, unfit: Optional[dict] = None) -> list:
    """In parts: a text, or a pair of a name and the address of its widget.

    pages: what is known about each feature, by name
    unfit: see ``why_not_judged``
    """
    if not results:
        return [why_not_judged(results, unfit)]
    main, weak = _main_point(results, pages), [r for r in results if r.weak]
    if not weak:
        return main
    links = listed([[r.name, r.key] for r in weak])
    return [
        *main,
        *([" "] if main else []),
        *links,
        " passed, but on too few rows to rule out a change that matters.",
    ]


def _main_point(results: list, pages: dict) -> list:
    if all(r.status in (INFO, SKIP) for r in results):
        return [why_not_judged(results)]
    status = {r.id: r.status for r in results}
    schema = next((r for r in results if r.id == "SchemaMatch" and r.status == FAIL), None)
    lost = _said_of_columns(schema, ("missing_columns", "changed_types")) if schema else ""
    if lost:
        return [f"{lost}. Fix that first, because every comparison below depends on it."]
    if FAIL in (status.get("LabelLeakage"), status.get("IdentifierLeakage")):
        return [
            "Something gives the label away. Fix that first: until then, good scores mean little."
        ]
    quality = [r for r in results if r.id in QUALITY]
    poor = [r for r in quality if _broken_limits(r)]
    dropped = any(map(_dropped, poor))
    drifted = [
        name
        for name, page in pages.items()
        if any(n["check"] == "FeatureDrift" and n["bad"] for n in page["notes"])
    ]
    moved = drifted or status.get("MultivariateDrift") in (FAIL, WARN)
    if dropped and moved:
        return ["Quality dropped and the data drifted.", *_shared_cause(results, drifted)]
    if dropped and status.get("FeatureDrift") == PASS:
        return [
            "Quality dropped although the features did not drift. That points to overfitting, or "
            "to a change in how labels are made."
        ]
    if dropped:
        return [_went_from(next(filter(_dropped, poor)))]
    if poor:
        return [_below_the_limit(poor, bool(moved))]
    if moved:
        return _drift_story(quality)
    fresh = _said_of_columns(schema, ("new_columns",)) if schema else ""
    if fresh:
        return [f"{fresh}, which breaks your limit."]
    free = next((r for r in quality if r.status == INFO), None)
    if free:
        name = [free.name, free.id]
        return ["The scores of the model were not judged, because ", name, " has no limit yet."]
    return []


def _said_of_columns(schema: CheckResult, metrics: tuple) -> str:
    """What is wrong with the columns, by the limits that were broken: '1 column is missing'."""
    broken = {c.metric for c in schema.conditions if c.status in (FAIL, WARN)}
    words = {
        "missing_columns": ("is missing", "are missing"),
        "changed_types": ("has another type", "have another type"),
        "new_columns": ("is new", "are new"),
    }
    said = []
    for metric in metrics:
        n = schema.metrics.get(metric)
        if metric in broken and n:
            said.append(f"{plural(n, 'column')} {words[metric][n > 1]}")
    return "".join(listed(said))


def _broken_limits(result: CheckResult) -> list:
    """Those that are about how good the model is, and not about how many rows tell it."""
    broken = (c for c in result.conditions if c.status in (FAIL, WARN))
    return [c for c in broken if c.metric != "coverage" and not counts_rows(c.metric)]


def _drift_story(quality: list) -> list:
    passed = [r for r in quality if r.status == PASS]
    if not passed:
        return ["The data drifted. Whether that hurts the model was not checked here."]
    if any(map(_dropped, passed)):
        return ["The data drifted and quality dropped, but it still keeps to your limit."]
    if any(r.weak for r in passed):  # which the reader hears about next
        return ["The data drifted."]
    why = next(filter(None, map(_cannot_compare, passed)), "")
    if why:
        return [f"The data drifted. Quality keeps to your limit, but {why} whether it changed."]
    return ["The data drifted, but quality held up."]


def _usual_limit(result: CheckResult) -> Op:
    """What counts as worse than on the reference, as in the check itself."""
    score = QUALITY[result.id]
    return no_worse_than_reference(score.tolerance, score.more_is_better)


def _cannot_compare(result: CheckResult) -> str:
    """Why nobody can tell from two scores whether quality changed, and empty when it can be told.
    A limit of yours may need no reference, so the check itself has no reason to say this."""
    metric, found = QUALITY[result.id].metric, result.metrics
    if found.get(f"reference_{metric}") is None:
        return "there is no reference score to tell"
    shares = (found.get(f"{side}prediction_coverage") or 0 for side in ("", "reference_"))
    if min(shares) < NEARLY_ALL or _usual_limit(result).weak(found, metric):
        return "too few rows have a score to tell"
    return ""


def _dropped(result: CheckResult) -> bool:
    """Whether a model does worse than on the reference, by more than chance explains."""
    metric, found = QUALITY[result.id].metric, result.metrics
    value = found.get(metric)
    return value is not None and _usual_limit(result).test(value, found, metric) is False


def _went_from(result: CheckResult) -> str:
    """How far quality dropped, when no check of the data can tell more about it."""
    metric, found = QUALITY[result.id].metric, result.metrics
    label, fmt = result.labels[metric]
    ends = (fmt_value(found[k], fmt) for k in (f"reference_{metric}", metric))
    return "Quality dropped: {} went from {} to {}.".format(label, *ends)


def _below_the_limit(poor: list, moved: bool) -> str:
    """Quality that breaks a limit of yours, without having dropped."""
    better = filter(None, (_improved(r, c) for r in poor for c in _broken_limits(r)))
    said = next(better, "")
    if said:
        return said
    for r in poor:
        score = QUALITY[r.id]
        now, before = (r.metrics.get(k) for k in (score.metric, f"reference_{score.metric}"))
        if now is not None and before is not None:
            was_better = before > now if score.more_is_better else before < now
            word = "hardly" if was_better else "no"
            return f"Quality misses your limit, and it was {word} better on the reference."
    if moved:
        return (
            "Quality misses your limit, and the data drifted. Whether that is the reason can't be "
            "told without scores on the reference."
        )
    return "Quality misses your limit."


def _improved(result: CheckResult, broken: ConditionResult) -> str:
    """What to say about a number that is much better than on the reference, and still breaks its
    limit. Empty for any other."""
    metric, found = broken.metric, result.metrics
    now, before = broken.value, found.get(f"reference_{metric}")
    if now is None or before is None or isinstance(now, str):
        return ""
    too_low = broken.low is not None and now <= broken.low
    noise = math.hypot(*(found.get(f"{side}noise.{metric}") or 0 for side in ("", "reference_")))
    room = max(QUALITY[result.id].tolerance * abs(before), 2.33 * noise)
    if (now - before if too_low else before - now) <= room:
        return ""
    ends = f"from {fmt_value(before, broken.fmt)} to {fmt_value(now, broken.fmt)}"
    limit = f"below your required minimum of {fmt_value(broken.low, broken.fmt)}"
    if not too_low:
        limit = f"above your allowed maximum of {fmt_value(broken.high, broken.fmt)}"
    return f"{broken.label} improved {ends}, but remains {limit}."


def why_not_judged(results: list, unfit: Optional[dict] = None) -> str:
    """The reason when no check gave a verdict.

    unfit: {check that is for another kind of data: why}
    """
    if not results:
        if not unfit:
            return "There are no checks."
        whys = [f"{name} {small(why)}." for name, why in unfit.items()]
        return " ".join(["No check fits these data.", *whys[:3]])
    reasons = Counter(r.summary for r in results if r.status == SKIP)
    skipped, every = sum(reasons.values()), len(results)
    if not skipped:
        return "The check has no limit." if every == 1 else "None of the checks has a limit."
    reason, n = reasons.most_common(1)[0]
    why = small(reason)
    if n < skipped:
        why = f"{n} of them: {why}"
    if skipped < every:
        which = f"{says(every - skipped, 'check', 'have')} no limit, and {skipped}"
    else:
        which = "The check" if every == 1 else f"All {every} checks"
    return f"{which} {'was' if skipped == 1 else 'were'} skipped ({why})."


def _shared_cause(results: list, drifted: list) -> list:
    """The drifted features that the model relies on most."""
    rank = {}
    for r in results:
        if r.id == "FeatureImportance":
            rank = {
                name: i
                for i, (name, notes) in enumerate(r.features.items())
                if notes[0][0].startswith("Number")
            }
    both = sorted((n for n in drifted if n in rank), key=rank.get)[:3]
    if not both:
        return []
    verb = "is" if len(both) == 1 else "are"
    links = listed([[name, f"feature={name}"] for name in both])
    return [" The model relies on ", *links, f", which {verb} among the drifted features."]


# Checks that see one and the same problem from two sides.
SAME_PROBLEM = (
    ("MissingValues", "NewMissingValues"),
    ("SpellingVariants", "NewCategories"),
    ("FeatureDrift", "MultivariateDrift"),
    ("Outliers", "OutOfRange"),
)


def same_cause(pages: dict) -> dict:
    """{check: a name that it shares with the check that found the same problem}.

    Both have to be about the same features: all of those in one are in the other as well.
    """
    found: dict = {}
    for name, page in pages.items():
        for n in page["notes"]:
            if n["bad"]:
                found.setdefault(n["check"], set()).add(name)
    out = {}
    for one, other in SAME_PROBLEM:
        a, b = found.get(one, set()), found.get(other, set())
        if a and b and (a <= b or b <= a):
            out[one] = out[other] = one
    return out


def same_features(pages: dict) -> dict:
    """{check: {another one that found a problem in the same features: those features}}."""
    out: dict = {}
    for name, page in pages.items():
        found = dict.fromkeys(n["check"] for n in page["notes"] if n["bad"])
        for one, other in permutations(found, 2):
            out.setdefault(one, {}).setdefault(other, []).append(name)
    return out

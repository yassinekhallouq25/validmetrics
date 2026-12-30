"""What the checks that score all predictions share."""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np

from ...core import finite_or_none
from ...display import blocks as B
from ...display.examples import spread_out
from ...errors import Unavailable
from ...wording import plural, says
from ..shared.heart import BY_HEART, GUESS, NOT_SAID
from .base import PROBA, REBUILT, ROWS, ModelCheck, rows_behind

LIKE_NOW = 20  # rows (see ``of_few_rows``)


def if_there(rows: Callable, which: str = "reference") -> Any:
    """What ``ctx.predictions.scored`` or ``.chances`` returns for one side, or None when it lacks a
    label or what the model said."""
    try:
        return rows(which)
    except Unavailable:
        return None


def rows_used(ctx, scored: Optional[int] = None, which: str = "current") -> dict:
    """How many rows stand behind a score, as metrics (see ``rows_behind``)."""
    return rows_behind(ctx.has_label(which), ctx.predictions.there(which), scored)


def rows_rated(ctx, which: str = "current") -> dict:
    """The same for a score that needs probabilities, and how many of them did not add up to 1."""
    known, sure = ctx.has_label(which), ctx.predictions.with_proba(which)
    odd = int((known & sure & ctx.predictions.rebuilt(which)).sum())
    return {**rows_behind(known, sure, names=PROBA), REBUILT: odd}


def about_rebuilt(metrics: dict, classes: Sequence, scores: str, side: str = "") -> str:
    """A sentence about the rows whose probabilities don't add up to 1 as they came. Empty when
    there are none.

    scores: what rests on them, such as 'The Brier score'
    side:   'reference_' for those of the reference
    """
    odd, rows = metrics.get(f"{side}{REBUILT}"), metrics[f"{side}total_rows"]
    if not odd:
        return ""
    where = " of the reference" if side else ""
    start = f"In {odd:,} of {plural(rows, 'row')}{where}, the"
    if len(classes) == 2:
        return (
            f"{start} two probabilities don't add up to 1, or one is missing. {scores} go by that "
            f"of {classes[1]} exactly as you gave it, and by what the other leaves over where it "
            "is missing."
        )
    return (
        f"{start} rounded probabilities don't add up to 1. {scores} use corrected ones, each moved "
        "by no more than rounding explains."
    )


def never_learned(new: dict) -> str:
    """A sentence about rows of classes that the model does not know. ``new``: {class: rows}"""
    if not new:
        return ""
    many = says(sum(new.values()), "row", "have")
    return f"{many} a label that the model never learned ({', '.join(new)})."


def can_compare(ctx) -> bool:
    """Whether the reference has labels, and predictions or a model that makes them. Any of these
    can still be missing."""
    ds = ctx.reference
    if ds is None or ds.label is None or not ctx.predictions.known("reference"):
        return False
    return bool(ctx.has_label("reference").any())


def true_and_predicted(ctx) -> dict:
    """What to show beside a row to see how the model did there."""
    s, size = ctx.predictions.scored(), len(ctx.current)
    places = np.flatnonzero(ctx.predictions.kept())
    true, said = s.as_given()
    return {"True": spread_out(true, places, size), "Predicted": spread_out(said, places, size)}


def of_few_rows(noise: float, rows: int, other: float) -> float:
    """How much a score of so many rows of the reference varies.

    A few of them can all be right by chance, as if there was no noise. Then any mistake now looks
    like a drop. So the mistakes of the current data count too, like those of ``LIKE_NOW`` rows.

    noise, other: how much it varies with the mistakes of the reference, and with those of now
    """
    share = LIKE_NOW / (rows + LIKE_NOW)
    return float(np.hypot(np.sqrt(1 - share) * noise, np.sqrt(share) * other))


def with_reference(now: dict, old: Optional[dict]) -> dict:
    """The metrics, plus the reference's as 'reference_<name>', where limits look for them."""
    return {**now, **{f"reference_{k}": v for k, v in (old or {}).items()}}


class QualityCheck(ModelCheck):
    """The scores of a model next to those on the reference, with your own metrics added."""

    weight = 9
    question = "How good are the predictions, and do they hold up against the reference?"
    advice = (
        "If quality dropped, look at the drift checks for what changed. If the reference is the "
        "training data, the model may be overfitting: simplify or regularise it."
    )
    headline: tuple = ()  # the metrics shown first
    by_proba: tuple = ()  # the scores that need probabilities
    yours_rest_on = "prediction_coverage"  # the share of rows that your own metrics get

    def __init__(self, scorers=None):
        """scorers: extra metrics by name.

        Classification functions get (true, predicted, probabilities) for the rows that have all
        three, regression (true, predicted).
        """
        super().__init__()
        self.scorers = dict(scorers or {})
        for name in self.scorers:
            if (
                name in self.labels
                or name in ROWS
                or name.startswith(
                    ("reference_", "noise.", "f1.", "precision.", "recall.", "roc_auc.")
                )
            ):
                raise ValueError(f"Reserved metric name {name!r}. Choose a different scorer name.")

    def _no_fail_by_heart(self, found, limits: list) -> list:
        """The same limits, and none of them fails when the reference only looks better because the
        model learned from it. They still warn, and tell that they would have failed."""
        return [c.only_warns(GUESS) for c in limits] if found.data.get("by_heart") else limits

    def _rests_on(self, metric):
        if metric in self.scorers:
            return self.yours_rest_on
        by_proba = metric.partition(".")[0] in self.by_proba
        return "proba_coverage" if by_proba else self.rests_on

    def _rows(self, ctx, which: str) -> dict:
        """How many rows of one side are behind the scores."""
        return rows_used(ctx, which=which)

    def _of_both(self, ctx, now: dict, old: Optional[dict]) -> dict:
        """The scores of both sides, with how many rows are behind them."""
        if can_compare(ctx):
            old = {**(old or {}), **self._rows(ctx, "reference")}
        return with_reference({**now, **self._rows(ctx, "current")}, old)

    def _about_reference(self, found) -> list:
        """What to say about its rows, in sentences."""
        if found.metrics.get("reference_prediction_coverage") == 0:
            why = "no rows have both a label and a prediction"  # as in ``MultilabelQuality``
            return [f"The reference has nothing to compare with: {why}."]
        if found.by_heart:
            return [
                BY_HEART,
                NOT_SAID if found.unsaid else "",
                *self._about_gaps(found, "reference_"),
            ]
        return self._about_gaps(found, "reference_") if found.compared else []

    def _no_value(self, scores: dict) -> dict:
        """{a metric of yours that came to nothing: why}"""
        odd = {name: scores[name] for name in self.scorers if finite_or_none(scores[name]) is None}
        return {name: f"your function returned {v}" for name, v in odd.items()}

    def _about_yours(self, found) -> list:
        """A sentence for each of these. Those that have a limit are named with it."""
        limited, odd = {c.metric for c in self._custom}, self._no_value(found.metrics)
        return [
            f"{self.label_of(name)[0]} has no value, because {why}."
            for name, why in odd.items()
            if name not in limited
        ]

    def _tiles(self, found) -> dict:
        """The headline numbers, next to those of the reference."""
        metrics, tiles = found.metrics, []
        for k in (*self.headline, *self.scorers):
            if finite_or_none(metrics[k]) is None:
                continue
            label, fmt = self.label_of(k)
            error, ref = metrics.get(f"noise.{k}"), metrics.get(f"reference_{k}")
            error = 1.96 * error if error else None
            tiles.append(B.item(label, metrics[k], fmt=fmt, ref=ref, error=error))
        return B.stats(tiles)

"""What the checks that score all predictions share."""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

from ...core import finite_or_none
from ...display import blocks as B
from ...display.examples import spread_out
from ...errors import Unavailable
from .base import PROBA, ROWS, ModelCheck, most_rows, rows_behind


def if_there(rows: Callable, which: str = "reference") -> Any:
    """What ``ctx.predictions.scored`` or ``.chances`` returns for one side, or None when it lacks a
    label or what the model said."""
    try:
        return rows(which)
    except Unavailable:
        return None


def unanswered(ctx) -> int:
    """How many rows have a label but no prediction."""
    return int((ctx.has_label() & ~ctx.predictions.there()).sum())


def rows_used(ctx, scored: Optional[int] = None) -> dict:
    """How many rows stand behind a score, as metrics (see ``rows_behind``)."""
    return rows_behind(ctx.has_label(), ctx.predictions.there(), scored)


def rows_rated(ctx) -> dict:
    """The same for a score that needs probabilities."""
    return rows_behind(ctx.has_label(), ctx.predictions.with_proba(), names=PROBA)


def true_and_predicted(ctx) -> dict:
    """What to show beside a row to see how the model did there."""
    s, size = ctx.predictions.scored(), len(ctx.current)
    places = np.flatnonzero(ctx.predictions.kept())
    return {"True": spread_out(s.y, places, size), "Predicted": spread_out(s.pred, places, size)}


def with_reference(now: dict, old: Optional[dict]) -> dict:
    """The metrics, plus the reference's as 'reference_<name>', where limits look for them."""
    return {**now, **{f"reference_{k}": v for k, v in (old or {}).items()}}


class QualityCheck(ModelCheck):
    """The scores of a model next to those on the reference, with your own metrics added."""

    weight = 9
    question = "How good are the predictions, and do they hold up against the reference?"
    advice = (
        "A large drop since the training set points to overfitting: simplify or regularise the "
        "model. For a drop since an earlier batch, look at the drift checks for the cause."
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

    def _rests_on(self, score: str) -> str:
        """The share of rows that counts for this score."""
        if score in self.scorers:
            return self.yours_rest_on
        return "proba_coverage" if score in self.by_proba else "prediction_coverage"

    def _on_most_rows(self, found) -> list:
        """What comes with a limit on a score, yours or the one against the reference: a score of a
        few rows says nothing about the others."""
        judged = self._limited()
        if found.metrics.get(f"reference_{self.headline[0]}") is not None:
            judged.add(self.headline[0])
        shares = sorted({*map(self._rests_on, judged)})
        return [limit for share in shares for limit in most_rows(found, share)]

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

"""What every check on the model builds on."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ...core import FAIL, WARN, Check, Condition, Measured, gte
from ...data.predictions import NEARLY_ALL
from ...wording import not_counted

# How many rows stand behind a score, under the same names in every check that has one.
ROWS = {
    "total_rows": ("Rows", "int"),
    "evaluated_rows": ("Rows that were scored", "int"),
    "excluded_rows": ("Rows that were left out", "int"),
    "label_coverage": ("Share of rows with a label", "pct"),
    "prediction_coverage": ("Share of labelled rows with a prediction", "pct"),
    "missing_predictions": ("Labelled rows without a prediction", "int"),
    "proba_coverage": ("Share of labelled rows with a probability", "pct"),
    "missing_probas": ("Labelled rows without a probability", "int"),
    "rebuilt_probas": ("Labelled rows whose probabilities did not add up to 1", "int"),
    "decided_share": ("Share of rows with a probability that have a most likely class", "pct"),
    "undecided_rows": ("Rows with the same probability for every class", "int"),
    "scorer_coverage": ("Share of labelled rows that your own metrics get", "pct"),
    "missing_for_scorers": ("Labelled rows that your own metrics don't get", "int"),
    "mape_coverage": ("Scored rows used for MAPE", "pct"),
    "mape_excluded_rows": ("Zero targets excluded from MAPE", "int"),
    "charted_rows": ("Rows in the periods of the chart", "int"),
    "compared_rows": ("Rows in the groups that were compared", "int"),
}
PREDICTION = ("prediction_coverage", "missing_predictions")
PROBA = ("proba_coverage", "missing_probas")
REBUILT = "rebuilt_probas"
DECIDED = ("decided_share", "undecided_rows")
SCORERS = ("scorer_coverage", "missing_for_scorers")
NO_ANSWER = (
    "Find out why these rows got no answer, such as a gap in a feature or a call that failed. "
    "Until then, the scores say nothing about them, and they are often the hard ones."
)


def counts_rows(metric: str) -> bool:
    """Whether it tells how many rows are behind a score, here or on the reference, and not how
    good that one is."""
    return metric.removeprefix("reference_") in ROWS


def rows_behind(
    labelled: np.ndarray, said: np.ndarray, scored: Optional[int] = None, names: tuple = PREDICTION
) -> dict:
    """The numbers of ``ROWS``.

    labelled, said: True for each row that has a label, and for each that has a prediction, or a
            probability for the scores that need one
    scored: how many rows were scored, when not all that have both
    names:  what to call the share of labelled rows that have it, and the number of the others
    """
    both, known = int((labelled & said).sum()), int(labelled.sum())
    scored = both if scored is None else int(scored)
    return {
        "total_rows": len(labelled),
        "evaluated_rows": scored,
        "excluded_rows": len(labelled) - scored,
        "label_coverage": known / len(labelled),
        **dict(zip(names, (both / known, known - both))),
    }


class ModelCheck(Check):
    """About the answers of a model, or about the model itself."""

    group = "Model"
    rests_on = "prediction_coverage"  # the share of rows that counts for its scores

    def evaluate(self, ctx):
        res = super().evaluate(ctx)
        limits = (c for c in res.conditions if c.status in (FAIL, WARN))
        broken = {c.metric.removeprefix("reference_") for c in limits}
        # What a check advises about a bad score is no help when only the answers are missing.
        about_answers = {*PREDICTION, *PROBA, *DECIDED, *SCORERS}
        if broken and broken <= about_answers and res.advice == self.advice:
            res.advice = NO_ANSWER
        return res

    def label_of(self, metric: str) -> tuple:
        return ROWS.get(metric) or super().label_of(metric)

    def _rests_on(self, metric: str) -> str:
        """The share of rows that counts for this score, such as 'roc_auc' or 'recall.yes'."""
        return self.rests_on

    def _has_limit_on(self, metric: str) -> bool:
        """Whether you set a limit on it yourself."""
        return any(c.metric == metric for c in self._custom)

    def _on_most_rows(self, found: Measured, limits: Sequence = (), always: Sequence = ()) -> list:
        """What comes with a limit on a score: nearly all rows with a label have to count for it,
        because a few say nothing about the others. That goes for the reference too, when the limit
        compares with it. These limits are only there when they are broken, because to have an
        answer says nothing about how good it is.

        limits: those of the check itself
        always: the shares that have to be high in any case
        """
        yours, metrics = {c.metric for c in self._custom}, found.metrics
        needed = dict.fromkeys(always)
        for c in (*(c for c in limits if c.metric not in yours), *self._custom):
            if counts_rows(c.metric) or c.op.bounds(metrics, c.metric) is None:
                continue  # it is about no score, or has nothing to compare with
            score = c.metric.removeprefix("reference_")
            share = self._rests_on(score)
            if score == c.metric:
                needed[share] = None
            if score != c.metric or c.op.needs_reference(metrics, c.metric):
                needed[f"reference_{share}"] = None
        shares = {k: metrics.get(k) or 0 for k in needed}  # with 0, there is no score at all
        return [
            Condition(k, gte(NEARLY_ALL), WARN) for k, v in shares.items() if 0 < v < NEARLY_ALL
        ]

    def _about_gaps(self, found: Measured, side: str = "") -> list:
        """The labelled rows that count for no score, in sentences.

        side: 'reference_' for those of the reference, as in the names of its numbers
        """
        lost, where = found.metrics[f"{side}missing_predictions"], "On the reference, "
        return [not_counted(lost, "prediction", where=where if side else "")]

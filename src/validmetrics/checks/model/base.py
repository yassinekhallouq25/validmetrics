"""What every check on the model builds on."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ...core import FAIL, WARN, Check, Condition, Measured, gte
from ...data.predictions import NEARLY_ALL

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
    "scorer_coverage": ("Share of labelled rows that your own metrics get", "pct"),
    "missing_for_scorers": ("Labelled rows that your own metrics don't get", "int"),
    "mape_coverage": ("Scored rows used for MAPE", "pct"),
    "mape_excluded_rows": ("Zero targets excluded from MAPE", "int"),
    "charted_rows": ("Rows in the periods of the chart", "int"),
    "compared_rows": ("Rows in the groups that were compared", "int"),
}
PREDICTION = ("prediction_coverage", "missing_predictions")
PROBA = ("proba_coverage", "missing_probas")
SCORERS = ("scorer_coverage", "missing_for_scorers")
NO_ANSWER = (
    "Find out why these rows got no answer, such as a gap in a feature or a call that failed. "
    "Until then, the scores say nothing about them, and they are often the hard ones."
)


def counts_rows(metric: str) -> bool:
    """Whether it tells how many rows are behind a score, and not how good that one is."""
    return metric in ROWS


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


def most_rows(found: Measured, coverage: str) -> list:
    """The limit that nearly all rows with a label are behind a score. It is only there when it is
    broken, because to have an answer says nothing about how good it is."""
    share = found.metrics.get(coverage)
    return [Condition(coverage, gte(NEARLY_ALL), WARN)] if share and share < NEARLY_ALL else []


class ModelCheck(Check):
    """About the answers of a model, or about the model itself."""

    group = "Model"

    def evaluate(self, ctx):
        res = super().evaluate(ctx)
        broken = {c.metric for c in res.conditions if c.status in (FAIL, WARN)}
        # What a check advises about a bad score is no help when only the answers are missing.
        if broken and broken <= {*PREDICTION, *PROBA, *SCORERS} and res.advice == self.advice:
            res.advice = NO_ANSWER
        return res

    def _limited(self) -> set:
        """The scores that have a limit of yours. The number of rows behind them is no score."""
        return {c.metric.partition(".")[0] for c in self._custom} - {*ROWS}

    def label_of(self, metric: str) -> tuple:
        return ROWS.get(metric) or super().label_of(metric)

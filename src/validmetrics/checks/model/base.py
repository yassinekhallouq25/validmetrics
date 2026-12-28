"""What every check on the model builds on."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ...core import Check

# How many rows stand behind a score, under the same names in every check that has one.
ROWS = {
    "total_rows": ("Rows", "int"),
    "evaluated_rows": ("Rows that were scored", "int"),
    "excluded_rows": ("Rows that were left out", "int"),
    "label_coverage": ("Share of rows with a label", "pct"),
    "prediction_coverage": ("Share of labelled rows with a prediction", "pct"),
    "missing_predictions": ("Labelled rows without a prediction", "int"),
}


def rows_behind(labelled: np.ndarray, said: np.ndarray, scored: Optional[int] = None) -> dict:
    """The numbers of ``ROWS``.

    labelled, said: True for each row that has a label, and for each that has a prediction
    scored: how many rows were scored, when not all that have both
    """
    both, known = int((labelled & said).sum()), int(labelled.sum())
    scored = both if scored is None else int(scored)
    return {
        "total_rows": len(labelled),
        "evaluated_rows": scored,
        "excluded_rows": len(labelled) - scored,
        "label_coverage": known / len(labelled),
        "prediction_coverage": both / known,
        "missing_predictions": known - both,
    }


class ModelCheck(Check):
    """About the answers of a model, or about the model itself."""

    group = "Model"

    def label_of(self, metric: str) -> tuple:
        return ROWS.get(metric) or super().label_of(metric)

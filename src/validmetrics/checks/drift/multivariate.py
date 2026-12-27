"""Drift of all features together: can a model tell the two datasets apart?"""

from __future__ import annotations

import io
import warnings
from contextlib import redirect_stderr
from typing import NamedTuple

import numpy as np
import pandas as pd
from joblib import cpu_count  # comes with scikit-learn, like threadpoolctl
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from ...calc.encode import encode
from ...core import FAIL, WARN, Condition, Measured, Shown, lt
from ...display import blocks as B
from ...errors import Unavailable
from ...wording import fmt_value
from .base import DriftCheck


def _count_cores_in_silence():
    """joblib counts them once, for the first boosted model of a session. Where Windows doesn't
    tell how many there are, it prints a traceback above your report, although all goes well."""
    with warnings.catch_warnings(), redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        cpu_count(only_physical_cores=True)


class _Clue(NamedTuple):
    column: str
    feature: str  # what the column belongs to: a text has several, one per property
    aspect: str
    drop: float  # of the separation score, when the column is shuffled


class MultivariateDrift(DriftCheck):
    name = "Combined drift"
    aka = "multivariate drift, whole dataset drift, domain classifier"
    weight = 3
    question = "Can a model tell the two datasets apart, even when single features look fine?"
    advice = (
        "Start with the features listed first: they separate the datasets best. If they are "
        "timestamps or IDs, exclude them from the features."
    )
    labels = {"domain_auc": ("Separation score (AUC)", "score")}

    def __init__(self, sample: int = 10000):
        super().__init__()
        self.sample = sample

    def default_conditions(self, found):
        # With few rows, an AUC well above 0.5 happens by chance, so the limits move up. The two
        # halves test each other, which adds a third to the noise of an ordinary AUC.
        rows = found.rows_each
        noise = float(np.sqrt((2 * rows + 1) / (12 * rows * rows)))
        return [
            Condition("domain_auc", lt(round(max(0.6, 0.5 + 4 * noise), 3)), WARN),
            Condition("domain_auc", lt(round(max(0.75, 0.5 + 6 * noise), 3)), FAIL),
        ]

    def measure(self, ctx):
        frames = ctx.frames
        cols = frames.columns()
        if not cols:
            raise Unavailable("Needs a numeric, categorical or text feature")
        n = min(len(ctx.reference), len(ctx.current), self.sample)
        if n < 50:
            raise Unavailable("Needs at least 50 rows on each side")
        sides = [
            frames.of(k)[cols].sample(n, random_state=ctx.seed) for k in ("reference", "current")
        ]
        X = encode(pd.concat(sides, ignore_index=True), frames.kinds)
        y = np.repeat([0, 1], n)
        # Two halves that test each other, so that every row counts.
        Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.5, stratify=y, random_state=ctx.seed)
        _count_cores_in_silence()
        model = HistGradientBoostingClassifier(max_iter=60, max_depth=4, random_state=ctx.seed)
        # One thread: more save little here, and wait for each other when the machine is busy.
        with threadpool_limits(1, "openmp"):
            first, second = clone(model).fit(Xa, ya), clone(model).fit(Xb, yb)
            scores = (
                roc_auc_score(yb, first.predict_proba(Xb)[:, 1]),
                roc_auc_score(ya, second.predict_proba(Xa)[:, 1]),
            )
            auc = max(0.5, float(sum(scores)) / 2)
            drops = self._drops(first, Xb, yb, ctx.seed) if auc >= 0.55 else []
        clues = [
            _Clue(str(c), str(frames.base(c)), frames.aspect(c), float(v))
            for c, v in sorted(zip(cols, drops), key=lambda t: -t[1])[:12]
            if v > 0.002
        ]
        return Measured({"domain_auc": auc}, clues=clues, rows_each=n)

    @staticmethod
    def _drops(model, X, y, seed) -> np.ndarray:
        """How much the score drops when a column is shuffled, for each of them."""
        m = min(len(X), 2000)
        settings = dict(scoring="roc_auc", n_repeats=3, random_state=seed)
        return permutation_importance(model, X.iloc[:m], y[:m], **settings).importances_mean

    def show(self, found):
        auc, blocks = found.metrics["domain_auc"], []
        word = "cannot" if auc < 0.6 else "can partly" if auc < 0.75 else "can clearly"
        if found.clues:
            items = [B.item(c.column, c.drop) for c in found.clues]
            note = "Drop in separation score when the feature is shuffled."
            title = "Features that tell the datasets apart"
            blocks = [B.bars(title, items, "num", note=note, features=True)]
        said = f"A model {word} tell the two datasets apart "
        said += f"(AUC {fmt_value(auc)}, where 0.5 is a coin flip)."
        notes = {}
        if auc >= 0.6 and found.clues:
            first = found.clues[0]
            said += f" {first.column} gives it away most."
            text = f"{first.aspect}Tells the two datasets apart best of all features"
            notes = {first.feature: [(text, True)]}
        return Shown(said, blocks, notes)

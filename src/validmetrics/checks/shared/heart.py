"""Does a model only look worse because it knows the rows of the reference by heart?"""

from __future__ import annotations

from typing import NamedTuple, Optional

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ...calc.drift import measure_drift
from ...calc.encode import Unit, encode
from ...calc.kinds import NUM
from ...calc.scores import Scored, f1, f1_noise, ranking, regression_scores
from ...errors import Unavailable

NOT_SAID = (
    "If the model never saw these rows, say so, and this check judges in full: "
    "vm.Dataset(..., trained_on=False)."
)
FEW = 100  # rows of the reference are too few to learn from one half and test on the other
MOST = 20_000  # rows of each side to look at
BY_HEART = (
    "Part of this gap is expected, because the model probably knows its reference rows by heart. "
    "For a fair comparison, use rows that it never saw."
)


def knows_by_heart(ctx, same_answers: bool = False) -> bool:
    """Whether quality dropped although the data did not get harder and the model is not broken.

    A forest is nearly always right about the rows it learned from, and that says nothing about new
    ones. A small tree can't learn rows by heart. So when it does as well as before, the data are as
    they were. And a model that still beats that tree is not broken.

    same_answers: ask for more. The answers of the tree may not have drifted either
    """
    if ctx.reference.trained_on is False:
        return False  # you know it
    try:
        sides = [_Side.of(ctx, which) for which in ("reference", "current")]
    except Unavailable:
        return False
    old, now = sides
    lost_order = _lost_order(old, now)
    if len(old.y) < FEW or not (lost_order or _dropped(old, now)):
        return False
    X = encode(pd.concat([old.table, now.table], ignore_index=True), ctx.frames.kinds)
    half, end = len(old.y) // 2, len(old.y)
    tree, unit = _small_tree(X.iloc[:half], old.y[:half], now.classify, ctx.seed)
    said = unit.back(tree.predict(X.iloc[half:]))
    answers = said[end - half :]
    before, some = old.typical_loss(said[: end - half], slice(half, None))
    after, more = now.typical_loss(answers)
    least = 0.05 * (1 - before if now.classify else before)
    harder = after - before > max(least, 1.64 * np.hypot(some, more))
    if harder or now.loss(now.said)[0] >= now.loss(answers)[0]:
        return False
    if lost_order and now.order()[0] <= now.order(_chances(tree, X.iloc[end:], now.classes))[0]:
        return False
    return not (same_answers and _drifted(tree, X.iloc[half:end], X.iloc[end:]))


class _Side(NamedTuple):
    """Rows of one dataset with a label and a prediction, in random order."""

    y: np.ndarray
    said: np.ndarray  # by the model
    table: pd.DataFrame  # their features
    classify: bool
    seed: int
    proba: Optional[np.ndarray] = None  # for all of these rows, or not at all
    classes: tuple = ()

    @classmethod
    def of(cls, ctx, which: str) -> _Side:
        s, classify = ctx.predictions.scored(which), ctx.task == "classification"
        cols = ctx.frames.columns()
        if not cols:
            raise Unavailable("Needs a feature")
        some = np.random.default_rng(ctx.seed).permutation(len(s.y))[:MOST]
        table = ctx.frames.of(which)[cols].iloc[np.flatnonzero(ctx.predictions.kept(which))[some]]
        y, said = s.y[some], s.pred[some]
        if classify:
            y, said = y.astype(str), said.astype(str)
            if s.proba is not None and np.isfinite(s.proba).all():
                return cls(y, said, table, classify, ctx.seed, s.proba[some], tuple(ctx.classes))
        return cls(y, said, table, classify, ctx.seed)

    def order(self, proba: Optional[np.ndarray] = None) -> tuple:
        """(ROC AUC of these probabilities, how much that varies), by default of the model's."""
        return ranking(self.y, self.proba if proba is None else proba, list(self.classes))

    def loss(self, said: np.ndarray, rows: slice = slice(None)) -> tuple:
        """(how wrong these answers are, how much that varies by chance)"""
        y = self.y[rows]
        if self.classify:
            return 1 - f1(y, said), f1_noise(y, said, self.seed)
        scores = regression_scores(Scored(y, said, None))
        return scores["rmse"], scores.get("noise.rmse", 0.0)

    def typical_loss(self, said: np.ndarray, rows: slice = slice(None)) -> tuple:
        """The same, but the mean absolute error for numbers. The RMSE of prices is up to a few
        huge ones, which hide that all others got harder, or make it look so by chance."""
        if self.classify:
            return self.loss(said, rows)
        off = np.abs(self.y[rows] - said)
        return float(off.mean()), float(off.std() / len(off) ** 0.5)


def _dropped(old: _Side, now: _Side) -> bool:
    """Whether the model does so much worse than before that a check of its quality could fail."""

    def much_worse(measure) -> bool:
        (before, some), (after, more) = measure(old, old.said), measure(now, now.said)
        least = 0.15 * (1 - before) if now.classify else 0.3 * before
        return after - before > max(least, 2.33 * np.hypot(some, more))

    return much_worse(_Side.loss) or (not now.classify and much_worse(_Side.typical_loss))


def _lost_order(old: _Side, now: _Side) -> bool:
    """The same for the ROC AUC, which can drop while the classes stay as good as they were."""
    if old.proba is None or now.proba is None:
        return False
    (before, some), (after, more) = old.order(), now.order()
    if before is None or after is None:
        return False
    return before - after > max(0.15 * before, 2.33 * np.hypot(some, more))


def _chances(tree, X: pd.DataFrame, classes: tuple) -> np.ndarray:
    """The probabilities of a tree, with a column for each of these classes."""
    found = pd.DataFrame(tree.predict_proba(X), columns=tree.classes_)
    return found.reindex(columns=list(classes), fill_value=0.0).to_numpy()


def _drifted(tree, before: pd.DataFrame, now: pd.DataFrame) -> bool:
    """Whether the answers of a tree moved. Probabilities say more than classes."""

    def answers(X):
        sure = getattr(tree, "predict_proba", None)
        return pd.Series(tree.predict(X) if sure is None else sure(X)[:, -1])

    return measure_drift(answers(before), answers(now), NUM).drifted


def _small_tree(X: pd.DataFrame, y: np.ndarray, classify: bool, seed: int) -> tuple:
    """(a tree with 3 levels, the unit of its answers)"""
    settings = dict(max_depth=3, min_samples_leaf=5, random_state=seed)
    if classify:  # balanced, so that a rare class counts
        return DecisionTreeClassifier(class_weight="balanced", **settings).fit(X, y), Unit()
    unit = Unit.of(y)
    return DecisionTreeRegressor(**settings).fit(X, unit.put(y)), unit

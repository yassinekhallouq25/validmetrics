"""Does a model only look worse because it knows the rows of the reference by heart?"""

from __future__ import annotations

from typing import NamedTuple, Optional, Sequence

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
GUESS = "the model probably knows the reference by heart"  # why a failure becomes a warning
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
    fresh, trees = X.iloc[end:], []
    # Each half teaches one tree and tests the other. With a single tree, the answer would depend
    # on which rows it got.
    for learn, test in ((slice(half), slice(half, end)), (slice(half, end), slice(half))):
        tree, unit = _small_tree(X.iloc[learn], old.y[learn], now.classify, ctx.seed)
        trees.append(_Tree.of(tree, unit, (X.iloc[test], test), fresh, old, now))
    if _harder(trees, now) or not _beats(trees, now, lost_order, _decide_alike(old, now)):
        return False
    return not (same_answers and any(t.drifted for t in trees))


class _Tree(NamedTuple):
    """What a small tree tells about both datasets."""

    before: float  # its typical loss on the rows of the reference that it did not learn from
    after: float  # the same on the current rows
    noise: float  # how much the first two vary
    loss: float  # what the model is compared by
    order: Optional[float]  # ROC AUC on the current rows
    drifted: bool  # whether its answers moved

    @classmethod
    def of(cls, tree, unit: Unit, held: tuple, fresh: pd.DataFrame, old, now) -> _Tree:
        """held: the rows of the reference that it did not learn from, and where they are"""
        (table, rows), answers = held, unit.back(tree.predict(fresh))
        before, some = old.typical_loss(unit.back(tree.predict(table)), rows)
        after, more = now.typical_loss(answers)
        order = None
        if now.proba is not None:
            order = now.order(chances_of(tree, fresh, now.classes))[0]
        noise = float(np.hypot(some, more))
        return cls(before, after, noise, now.loss(answers)[0], order, _drifted(tree, table, fresh))


def _harder(trees: list, now: _Side) -> bool:
    """Whether the current rows are harder to predict than the reference was."""
    before, after, noise = (np.mean([t[k] for t in trees]) for k in range(3))
    least = 0.05 * (1 - before if now.classify else before)
    return bool(after - before > max(least, 1.64 * noise))


def _beats(trees: list, now: _Side, lost_order: bool, alike: bool) -> bool:
    """Whether the model still does better than each tree, which learned from half of the rows.

    lost_order: whether its probabilities are what got worse. Then they have to be better
    alike:      whether it makes classes from them as before. Then it is enough when they are. The
                trees give each class the same weight, and so they find more rows of a rare one
    """
    classes = now.loss(now.said)[0] < min(t.loss for t in trees)
    ours = None if now.proba is None else now.order()[0]
    theirs = [t.order for t in trees]
    order = ours is not None and None not in theirs and ours > max(theirs)
    return bool(order and (classes or alike)) if lost_order else bool(classes or order and alike)


def _decide_alike(old: _Side, now: _Side) -> bool:
    """Whether both sides got their classes from the probabilities in the same way: one threshold
    explains all of them, or the most likely class was taken."""
    if old.proba is None or now.proba is None:
        return False
    names = np.array(now.classes)
    if len(names) != 2:
        return all((names[s.proba.argmax(axis=1)] == s.said).mean() > 0.99 for s in (old, now))
    p = np.concatenate([old.proba[:, 1], now.proba[:, 1]])
    yes = np.concatenate([old.said, now.said]) == names[1]
    return bool(yes.all() or not yes.any() or p[~yes].max() <= p[yes].min())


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


def chances_of(tree, X: pd.DataFrame, classes: Sequence) -> np.ndarray:
    """The probabilities of a tree, with a column for each of these classes."""
    found = pd.DataFrame(tree.predict_proba(X), columns=[str(c) for c in tree.classes_])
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

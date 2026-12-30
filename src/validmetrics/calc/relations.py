"""How strongly columns are linked: with each other, and with the label."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.base import BaseEstimator
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ..errors import Unavailable
from .distances import cramers_v
from .encode import Unit, encode
from .kinds import NUM, TEXT
from .values import as_str, categories, counted_from, long_start, numbers

REST = "\ue000rest\ue000"  # stands for all rare categories. No text of yours is that

# ---- links between columns ----


def associations(df: pd.DataFrame, kinds: dict, pairs: Optional[Sequence] = None) -> np.ndarray:
    """Strength of the link between every pair of columns.

    Rank correlation for two numbers (signed), bias-corrected Cramér's V for two
    categories, and the correlation ratio for a number with a category (both 0 to 1).

    pairs: the only ones to work out, as positions of two columns
    """
    size = df.shape[1]
    pairs = [(i, j) for i in range(size) for j in range(i)] if pairs is None else pairs
    used = {k: df.iloc[:, k] for k in sorted({int(k) for pair in pairs for k in pair})}
    nums = {k: s for k, s in used.items() if kinds[s.name] == NUM}
    nums = {k: pd.Series(counted_from(s, long_start(s))) for k, s in nums.items()}
    codes = {k: _codes(s) for k, s in used.items() if k not in nums}
    ranks = {k: s.rank().to_numpy() for k, s in nums.items()}
    both = pd.DataFrame(nums).corr(method="spearman", min_periods=20) if nums else None
    out = np.eye(size)
    for i, j in pairs:
        if i in nums and j in nums:
            link = both.at[i, j]
        elif i in codes and j in codes:
            link = _category_link(codes[i], codes[j])
        else:
            number, category = (i, j) if i in nums else (j, i)
            link = _mixed_link(ranks[number], codes[category])
        out[i, j] = out[j, i] = link
    return out


def _codes(s: pd.Series, limit: int = 30, least: int = 5) -> np.ndarray:
    """Categories as numbers, with the rare ones folded together.

    A few rows of a category can agree with anything by chance. When all rare ones together are
    still too few, they count as the most common one.
    """
    t = categories(s)
    counts = t.value_counts().sort_index().sort_values(ascending=False, kind="stable")
    top = counts.index[:limit][counts[:limit] >= least]
    rare = ~t.isin(top)
    few = len(top) and rare.sum() < least
    return pd.factorize(t.mask(rare, top[0] if few else REST))[0]


def _category_link(a: np.ndarray, b: np.ndarray) -> float:
    shape = a.max() + 1, b.max() + 1
    table = np.bincount(a * shape[1] + b, minlength=shape[0] * shape[1]).reshape(shape)
    return cramers_v(table.astype(float))


def _mixed_link(x: np.ndarray, group: np.ndarray) -> float:
    """How much of a number's ranks the category explains.

    Epsilon squared, which is the correlation ratio without its bias towards many categories.
    """
    ok = np.isfinite(x)
    x, group, n = x[ok], group[ok], ok.sum()
    if n < 20 or np.ptp(x) == 0:
        return np.nan
    size, total = np.bincount(group), np.bincount(group, x)
    used = (size > 0).sum()
    means = np.divide(total, size, out=np.zeros(len(size)), where=size > 0)
    within = ((x - means[group]) ** 2).sum() / max(1, n - used)
    overall = ((x - x.mean()) ** 2).sum() / (n - 1)
    return np.sqrt(max(0.0, 1 - within / overall))


def shared_rows(df: pd.DataFrame, kinds: dict) -> np.ndarray:
    """For every pair of columns, in how many rows both have a value. A missing category is one."""
    there = [np.isfinite(numbers(df[c])) if kinds[c] == NUM else np.ones(len(df)) for c in df]
    there = np.column_stack(there).astype(float)
    return there.T @ there


def link_noise(levels_a: int, levels_b: int, rows: int, errors: float = 4.0) -> float:
    """How strong a link between unrelated columns can look by chance. Levels are 0 for numbers.

    Links with a category are square roots of a squared strength, whose noise grows with the
    number of categories.
    """
    rows = max(1, rows)
    base = errors / np.sqrt(rows)
    if not levels_a and not levels_b:
        return base
    free = [max(1, k - 1) for k in (levels_a, levels_b) if k]
    room = min(free) if len(free) == 2 else 1
    return float(max(base, np.sqrt(errors * np.sqrt(2 * np.prod(free)) / (rows * room))))


# ---- links with the label ----


def column_power(X: pd.DataFrame, label: pd.Series, kinds: dict, task: str, seed: int) -> tuple:
    """How well each column alone predicts the label, and the standard error of that.

    0 is guessing and 1 is perfect. Measured with small trees, by cross-validation. A gap can tell
    the label too, as in a column that is only filled in after a sale. A text goes by what other
    rows with exactly the same text have.
    """
    names, X = list(X.columns), encode(X, kinds, gaps_apart=True)
    size = dict(max_depth=4, min_samples_leaf=5, random_state=seed)
    if task == "classification":
        y = as_str(label).astype(str)
        found, counts = np.unique(y, return_counts=True)
        keep = np.isin(y, found[counts >= 3])
        X, y = X[keep], y[keep]
        if len(np.unique(y)) < 2:
            raise Unavailable("Needs at least two classes with three rows each")
        tree, judge = DecisionTreeClassifier(class_weight="balanced", **size), _recall_beyond_chance
        folds = StratifiedKFold
    else:
        start = long_start(label)
        y = counted_from(label, start) if start else label.to_numpy(dtype=float)
        y = Unit.of(y).put(y)
        if len(y) < 30:
            raise Unavailable("Needs at least 30 labelled rows")
        tree, judge = DecisionTreeRegressor(**size), _explained_variance
        folds = KFold
    # With few rows, it matters which of them a tree learns from. So these are drawn several times.
    draws = min(5, math.ceil(2500 / len(y)))
    splits = [folds(3, shuffle=True, random_state=seed + k) for k in range(draws)]
    power, noise = {}, {}
    for i, c in enumerate(names):
        model = _SameValue(task == "classification") if kinds[c] == TEXT else tree
        found = [judge(y, cross_val_predict(model, X[[i]], y, cv=split)) for split in splits]
        score, error = np.mean(found, axis=0)
        power[c] = float(np.clip(score, 0, 1))
        # The model itself also varies between samples; this roughly doubles the noise of the score.
        noise[c] = float(1.5 * error)
    return power, noise


def turned_around(before: tuple, now: tuple, kinds: dict, task: str, seed: int) -> list:
    """The columns that now say the opposite about the label. What a small tree learned from one of
    them before is wrong more often than guessing.

    before, now: (table with these columns, label) of each side
    """
    (old, was), (new, label) = before, now
    X = encode(pd.concat([old, new], ignore_index=True), kinds, gaps_apart=True)
    size = dict(max_depth=4, min_samples_leaf=5, random_state=seed)
    if task == "classification":
        was, label = (as_str(y).astype(str) for y in (was, label))
        tree = DecisionTreeClassifier(class_weight="balanced", **size)
        if len(np.unique(label)) < 2 or len(np.unique(was)) < 2:
            return []
    else:
        was, label = (pd.Series(np.asarray(y)).rank().to_numpy() for y in (was, label))
        tree = DecisionTreeRegressor(**size)
    need, out = max(3.0, float(sps.norm.isf(0.001 / len(X.columns)))), []
    for i, c in enumerate(old.columns):
        model = _SameValue(task == "classification") if kinds[c] == TEXT else tree
        said = model.fit(X[[i]][: len(old)], was).predict(X[[i]][len(old) :])
        if task == "classification":
            score, error = _recall_beyond_chance(label, said)
        else:
            score = float(np.corrcoef(said, label)[0, 1]) if np.ptp(said) else 0.0
            error = 1 / np.sqrt(len(label))
        if score < -need * error:
            out.append(c)
    return out


class _SameValue(BaseEstimator):
    """Answers with what the rows with the same value had. A tree can't tell many texts apart,
    because it only knows them by their place in a list.

    Values with fewer than ``least`` rows count as one, like in the leaves of the trees.
    """

    def __init__(self, classify: bool, least: int = 5):
        self.classify, self.least = classify, least

    def fit(self, X, y):
        code, values = pd.factorize(np.asarray(X)[:, 0])
        common = np.bincount(code) >= self.least
        place = np.where(common, np.cumsum(common), 0)  # 0 is for all rare values
        self.places_, row = dict(zip(values, place)), place[code]
        if self.classify:
            answers, which = np.unique(y, return_inverse=True)
            table = np.zeros((common.sum() + 1, len(answers)))
            np.add.at(table, (row, which), (1 / np.bincount(which))[which])  # as if equally common
            self.answers_ = answers[table.argmax(axis=1)]
        else:
            size = np.bincount(row, minlength=common.sum() + 1)
            total = np.bincount(row, y, minlength=len(size))
            self.answers_ = np.where(size, total / np.maximum(size, 1), np.mean(y))
        return self

    def predict(self, X):
        return self.answers_[[self.places_.get(v, 0) for v in np.asarray(X)[:, 0]]]


def least_change(before: pd.Series, now: pd.Series, task: str) -> float:
    """How much the power of a column has to change to stand out from chance, at worst: three
    standard errors of both, where a tree finds half of the rows of each class."""
    if task != "classification":
        error = 1.5 * 0.77 * np.sqrt(1 / len(before) + 1 / len(now))
    else:
        sides = [y.value_counts() for y in (before, now)]
        size = pd.concat(sides, axis=1).fillna(0).clip(lower=1)
        error = 1.5 * 0.5 * np.sqrt((1 / size).sum().sum()) / (len(size) - 1)
    return float(min(1.0, 3 * error))


def _recall_beyond_chance(y: np.ndarray, p: np.ndarray) -> tuple:
    classes = np.unique(y)
    recall = np.array([(p[y == v] == v).mean() for v in classes])
    size = np.array([(y == v).sum() for v in classes])
    chance = 1 / len(classes)
    error = np.sqrt((recall * (1 - recall) / size).sum()) / len(classes) / (1 - chance)
    return (recall.mean() - chance) / (1 - chance), error


def _explained_variance(y: np.ndarray, p: np.ndarray) -> tuple:
    score = r2_score(y, p)
    return score, 2 * np.sqrt(max(score, 0.01)) * (1 - max(score, 0.0)) / np.sqrt(len(y))

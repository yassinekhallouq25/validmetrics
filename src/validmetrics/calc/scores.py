"""How good predictions are, and how much each score would vary by chance."""

from __future__ import annotations

from typing import Callable, NamedTuple, Optional

import numpy as np
from scipy import stats as sps
from sklearn import metrics as M

from .values import counted_back, in_order, near_one, number_or_none


class Scored(NamedTuple):
    """The rows that have both a true value and a prediction."""

    y: np.ndarray
    pred: np.ndarray
    proba: Optional[np.ndarray]  # one column per class, with gaps in the rows that have none
    start: int = 0  # what was taken away from long whole numbers (see ``Target.start``)

    def as_given(self) -> tuple:
        """(true values, predictions) as they are in the data, to show or to pass on."""
        return counted_back(self.y, self.start), counted_back(self.pred, self.start)


class Chances(NamedTuple):
    """The rows that have both a true class and probabilities."""

    y: np.ndarray
    proba: np.ndarray  # one column per class


# ---- the two that stand for a model ----


def f1(y, p) -> float:
    return float(M.f1_score(y, p, average="macro", zero_division=0))


def rmse(y, p) -> float:
    (err,), power = near_one(p - y)
    return float(np.ldexp(np.sqrt(np.mean(err**2)), power))


# ---- F1, quick enough to repeat hundreds of times ----


def codes(*arrays) -> list:
    """The arrays as integer codes over their shared values, and the number of values."""
    joined = np.concatenate([np.asarray(a).astype(str) for a in arrays])
    names, flat = np.unique(joined, return_inverse=True)
    return [*np.split(flat.ravel(), np.cumsum([len(a) for a in arrays])[:-1]), len(names)]


def fast_f1(y: np.ndarray, p: np.ndarray, k: int) -> float:
    """Macro F1 for integer codes below k, over the classes that occur. Same as scikit-learn."""
    return _weighted_f1(y, p, k, None)


def _weighted_f1(y, p, k, weights):
    """Macro F1 using only marginal counts and true positives."""
    size = np.bincount(y, weights, minlength=k) + np.bincount(p, weights, minlength=k)
    same = y == p
    right = np.bincount(y[same], None if weights is None else weights[same], minlength=k)
    seen = size > 0
    return float((2 * right[seen] / size[seen]).mean()) if seen.any() else 0.0


def _f1_of(tables: np.ndarray) -> np.ndarray:
    """Macro F1 of a stack of confusion matrices."""
    size = tables.sum(axis=1) + tables.sum(axis=2)
    right = 2.0 * np.einsum("nii->ni", tables)
    each = np.divide(right, size, out=np.zeros(size.shape), where=size > 0)
    return each.sum(axis=1) / np.maximum(1, (size > 0).sum(axis=1))


def f1_noise(y, p, seed: int = 0, rows: int = 0, rounds: int = 200) -> float:
    """Standard error of macro F1: how much it would vary between samples of this size, or of so
    many ``rows``."""
    a, b, k = codes(y, p)
    rows = rows or len(a)
    rng = np.random.default_rng(seed)
    if k > 60:
        # Resample only observed pairs, one replicate at a time.
        pairs, counts = np.unique(a * k + b, return_counts=True)
        true, pred = np.divmod(pairs, k)
        probs = counts / counts.sum()
        scores = [_weighted_f1(true, pred, k, rng.multinomial(rows, probs)) for _ in range(rounds)]
        return float(np.std(scores))
    table = np.bincount(a * k + b, minlength=k * k) / len(a)
    draws = rng.multinomial(rows, table / table.sum(), size=rounds)
    return float(_f1_of(draws.reshape(rounds, k, k)).std())


# ---- all scores of one set of predictions ----


def others(classes: list, *values) -> list:
    """The classes in these values that are not among the known ones, such as a new one in the
    label that the model never learned."""
    return in_order({c for v in values for c in set(v.astype(str))} - {*classes})


def classification_scores(
    s: Scored,
    classes: list,
    chances: Optional[Chances] = None,
    seed: int = 0,
    scorers: Optional[dict] = None,
) -> dict:
    """Overall scores, then those of each class.

    Averages cover every class that occurs in the labels or the predictions, as in scikit-learn. A
    class that the model can't predict counts as 0. A class without a row has no recall and no F1
    of its own.

    classes: those the model can predict, with the positive one last if there are two
    chances: the rows with probabilities, for the scores that need them
    scorers: extra metrics by name, as functions of (true, predicted, probabilities). They get the
        rows of ``for_scorers``
    """
    y, p = s.y.astype(str), s.pred.astype(str)
    seen = [c for c in (*classes, *others(classes, y, p)) if (y == c).any() or (p == c).any()]
    precision, recall, f1_each, _ = M.precision_recall_fscore_support(
        y, p, labels=seen, average=None, zero_division=0
    )
    held = np.array([(y == c).any() for c in seen])
    out = {
        "accuracy": M.accuracy_score(y, p),
        "balanced_accuracy": recall[held].mean(),
        "f1": f1_each.mean(),
        "precision": precision.mean(),
        "recall": recall.mean(),
        "mcc": M.matthews_corrcoef(y, p) if len(seen) > 1 else 0.0,
        "roc_auc": None,
        "average_precision": None,
        "log_loss": None,
    }
    if chances is not None:
        out.update(_probability_scores(chances.y.astype(str), chances.proba, classes))
    if len(classes) == 2:
        out.update(_rates(y == classes[1], p == classes[1]))
    each = {"precision": precision, "recall": recall, "f1": f1_each}
    for c in (*classes, *others(classes, y, p)):
        i = seen.index(c) if c in seen else None
        for score, values in each.items():  # without a row of a class, nobody can tell its recall
            known = i is not None and (score == "precision" or held[i])
            out[f"{score}.{c}"] = values[i] if known else None
    out["noise.f1"] = f1_noise(y, p, seed)
    return {**_floats(out), **_yours(scorers, for_scorers(s)[:3])}


def for_scorers(s: Scored) -> Scored:
    """The rows that your own metrics get: those that also have probabilities, if there are any."""
    if s.proba is None:
        return s
    sure = np.isfinite(s.proba).all(axis=1)
    if not sure.any():
        return s._replace(proba=None)
    return s._replace(y=s.y[sure], pred=s.pred[sure], proba=s.proba[sure])


def _of_each_class(y: np.ndarray, classes: list) -> np.ndarray:
    """One column per class, True for the rows that have it."""
    return y[:, None] == np.array(classes, dtype=str)[None, :]


def brier(y: np.ndarray, proba: np.ndarray, classes: list) -> float:
    """The squared distance between probabilities and what happened, averaged over the rows. Of two
    classes, that of the positive one, and of more, the sum over all of them, as in scikit-learn.

    A class that the model can't predict had the probability 0.
    """
    hits = _of_each_class(y, classes)
    if len(classes) == 2:
        return float(np.mean((proba[:, 1] - hits[:, 1]) ** 2))
    unknown = ~hits.any(axis=1)
    return float(np.mean(((proba - hits) ** 2).sum(axis=1) + unknown))


def _probability_scores(y: np.ndarray, proba: np.ndarray, classes: list) -> dict:
    """One class against the rest: the positive class of two, or the average over all.

    A class that the model can't predict had the probability 0. Its rows are part of the rest.
    """
    hits = _of_each_class(y, classes)
    mixed = [k for k in range(len(classes)) if 0 < hits[:, k].sum() < len(y)]
    auc = {classes[k]: M.roc_auc_score(hits[:, k], proba[:, k]) for k in mixed}
    ap = {classes[k]: M.average_precision_score(hits[:, k], proba[:, k]) for k in mixed}
    noise = {classes[k]: auc_noise(hits[:, k], proba[:, k]) for k in mixed}
    share = proba / np.clip(proba.sum(axis=1, keepdims=True), 1e-12, None)
    log_loss = -np.log(np.clip((share * hits).sum(axis=1), 1e-15, 1)).mean()
    if not mixed:
        return {"log_loss": log_loss}
    if len(classes) == 2:  # the positive one may not occur
        pos = classes[1]
        return {
            "roc_auc": auc.get(pos),
            "average_precision": ap.get(pos),
            "log_loss": log_loss,
            "noise.roc_auc": noise.get(pos),
        }
    return {
        "roc_auc": np.mean(list(auc.values())),
        "average_precision": np.mean(list(ap.values())),
        "log_loss": log_loss,
        # The same rows are behind all of them, so their luck does not cancel out.
        "noise.roc_auc": np.mean(list(noise.values())),
        **{f"roc_auc.{c}": v for c, v in auc.items()},
    }


def ranking(y: np.ndarray, proba: np.ndarray, classes: list) -> tuple:
    """(ROC AUC, how much it varies by chance). It is None when there is nothing to rank."""
    found = _probability_scores(y.astype(str), proba, classes)
    return found.get("roc_auc"), found.get("noise.roc_auc")


def _right_side(yes: np.ndarray, p: np.ndarray) -> tuple:
    """For each row, the share of the other class that it is on the right side of: (those of the
    rows that have the class, those of all others). The average of either is the ROC AUC."""
    a, b = p[yes], p[~yes]
    ranks = sps.rankdata(np.concatenate([a, b]))
    of_yes = (ranks[: len(a)] - sps.rankdata(a)) / len(b)
    return of_yes, 1 - (ranks[len(a) :] - sps.rankdata(b)) / len(a)


def auc_noise(yes: np.ndarray, p: np.ndarray) -> float:
    """Standard error of the ROC AUC (DeLong): how much it would vary between such samples."""
    if min(yes.sum(), (~yes).sum()) < 2:
        return 0.5  # one row of a class can be anywhere
    return float(np.sqrt(sum(v.var(ddof=1) / len(v) for v in _right_side(yes, p))))


def better_order(y: np.ndarray, mine: np.ndarray, other: np.ndarray, classes: list) -> tuple:
    """(ROC AUC of these probabilities, that of others for the same rows, how sure it is that the
    first is higher). Luck that both share cancels out. None each when there is nothing to rank."""
    hits = _of_each_class(y.astype(str), classes)
    drawn = [1] if len(classes) == 2 else range(len(classes))
    found = []
    for k in (k for k in drawn if min(hits[:, k].sum(), (~hits[:, k]).sum()) > 1):
        a, b = (_right_side(hits[:, k], p[:, k]) for p in (mine, other))
        noise = sum((x - z).var(ddof=1) / len(x) for x, z in zip(a, b)) ** 0.5
        found.append((a[0].mean(), b[0].mean(), noise))
    if not found:
        return None, None, None
    ours, theirs, noise = np.mean(found, axis=0)
    lead = float(ours - theirs)
    sure = float(sps.norm.cdf(lead / noise)) if noise else 0.5 * (1 + float(np.sign(lead)))
    return float(ours), float(theirs), sure


def _rates(yes: np.ndarray, said: np.ndarray) -> dict:
    def rate(what, of):
        return (what & of).sum() / of.sum() if of.sum() else None

    return {
        "tpr": rate(said, yes),
        "fnr": rate(~said, yes),
        "fpr": rate(said, ~yes),
        "tnr": rate(~said, ~yes),
    }


def regression_scores(s: Scored, scorers: Optional[dict] = None) -> dict:
    """scorers: extra metrics by name, as functions of (true, predicted)."""
    (y, pred), power = near_one(s.y, s.pred)  # so that no square leaves the range of a float
    err = pred - y
    actual = s.y + float(s.start)
    size, some = np.abs(err), actual != 0
    # Errors keep the precision of centered integers. Restore the origin only
    # for the denominator, in the same power-of-two units as the errors.
    amounts = np.abs(np.ldexp(actual, -power)).sum()

    def back(v):
        return np.ldexp(v, power)

    out = {
        "rmse": back(rmse(y, pred)),
        "mae": back(size.mean()),
        "median_error": back(np.median(size)),
        "max_error": back(size.max()),
        # Rows whose true value is zero have no percentage error. They are left out instead of
        # exploding.
        "mape_coverage": some.mean(),
        "mape_excluded_rows": (~some).sum(),
        "mape": np.abs((s.pred - s.y)[some] / actual[some]).mean() if some.any() else None,
        # All errors together as a share of all amounts together, so small amounts and zeros count
        # for no more than they are.
        "wape": size.sum() / amounts if amounts else None,
        "r2": M.r2_score(y, pred) if len(y) > 1 else None,
        "bias": back(err.mean()),
    }
    if len(err) > 1:
        root = np.sqrt(len(err))
        out["noise.mae"] = back(size.std(ddof=1) / root)
        spread = (err**2).std(ddof=1) / root
        out["noise.rmse"] = back(spread / (2 * rmse(y, pred))) if out["rmse"] else 0.0
    return {**_floats(out), **_yours(scorers, s.as_given())}


def _yours(scorers: Optional[dict], rows: tuple) -> dict:
    return {
        name: by_your_function(fn, rows, f"The metric {name!r}")
        for name, fn in (scorers or {}).items()
    }


def by_your_function(fn: Callable, rows: tuple, what: str) -> Optional[float]:
    """The one number that a function of yours makes of these rows (see ``number_or_none``)."""
    try:
        v = fn(*rows)
    except Exception as e:
        raise ValueError(f"{what} failed: {type(e).__name__}: {e}") from e
    return number_or_none(v, what)


def _floats(scores: dict) -> dict:
    return {k: None if v is None else float(v) for k, v in scores.items()}

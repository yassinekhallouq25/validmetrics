"""Made-up data that several test files use."""

from pathlib import Path

import numpy as np
import pandas as pd

import validmetrics as vm
from validmetrics.data import Context

REPO = Path(__file__).parent.parent
BAD = ("warn", "fail")


def frame(n=1200, seed=0, shift=0.0):
    """Two numbers, a group g, and a yes/no label that the numbers explain. ``shift`` moves a."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(shift, 1, n), rng.normal(size=n)
    g = rng.choice(["x", "y", "z"], n)
    y = np.where(a + b + rng.normal(0, 0.5, n) > 0, "yes", "no")
    return pd.DataFrame({"a": a, "b": b, "g": g, "y": y})


def survey(n=400, seed=0):
    """Answers with so few different values that many rows are equal."""
    rng = np.random.default_rng(seed)
    age, region = rng.choice(["18-30", "31-50", "51+"], n), rng.choice(list("NESW"), n)
    score, visits = rng.integers(1, 6, n), rng.integers(0, 4, n)
    y = np.where(score + rng.normal(0, 2, n) > 3, "yes", "no")
    return pd.DataFrame({"age": age, "region": region, "score": score, "visits": visits, "y": y})


def ds(df, **kw):
    """A dataset with the label y."""
    return vm.Dataset(df, kw.pop("label", "y"), **kw)


def frame01(n=1500, seed=0, shift=0.0):
    """Like ``frame``, but the group is called c and the label is 0 or 1."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(shift, 1, n), rng.normal(0, 1, n)
    c = rng.choice(["x", "y", "z"], n)
    y = (a + b + rng.normal(0, 0.5, n) > 0).astype(int)
    return pd.DataFrame({"a": a, "b": b, "c": c, "y": y})


def pair01(**kw):
    """A current and a reference dataset."""
    return vm.Dataset(frame01(seed=1, **kw), "y"), vm.Dataset(frame01(seed=2), "y")


def told(story):
    """The summary as one text. Its parts are texts and links."""
    return "".join(part if isinstance(part, str) else part[0] for part in story)


def block(res, title):
    """The chart or table of a result whose title starts like this."""
    return next(b for b in res.blocks if (b.get("title") or "").startswith(title))


def with_scores(n=2000, seed=0):
    """Rows whose stored probability of 1 is right."""
    rng = np.random.default_rng(seed)
    p = rng.random(n)
    df = pd.DataFrame({"x": p, "g": rng.choice(["u", "v"], n), "p": p})
    return df.assign(y=(rng.random(n) < p).astype(int))


FORMS = [None, "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y %H:%M"]


def days(n, start="2024-01-01", within=400, form=None, seed=0):
    """Random dates, as dates or as strings."""
    when = np.random.default_rng(seed).integers(0, within, n)
    out = pd.Series(pd.Timestamp(start) + pd.to_timedelta(when, unit="D"))
    return out if form is None else out.dt.strftime(form)


def weekly(week, n=600, shift=0.0, **changes):
    """The rows of one week, with their dates. ``changes`` are columns to replace or add."""
    df = frame01(n, seed=100 + week, shift=shift)
    start = pd.Timestamp("2026-01-05") + pd.Timedelta(7 * week, "D")
    hours = np.random.default_rng(week).integers(0, 7 * 24, n)
    return df.assign(when=start + pd.to_timedelta(hours, unit="h"), **changes)


BITS = ["float16", "float32", "float64"]


class OfOneClass:
    """It only gives the probability of the second class, as some do."""

    def __init__(self, *classes):
        self.classes_ = np.array(classes)

    def predict_proba(self, X):
        return X["p"].to_numpy()


def counted_as_yes(p, threshold, way="given"):
    """(True for each row that counts as positive, the probability that decided)"""
    n = len(p)
    df = pd.DataFrame({"y": np.resize(["no", "yes"], n + 2), "gap": np.nan})
    df["p"] = np.concatenate([p, np.array([0, 1], dtype=p.dtype)])
    model, roles = None, {"proba": "p"}
    if way == "left over":  # by the other class
        roles = {"proba": {"no": "p", "yes": "gap"}}
    if way.startswith("model"):
        model, roles = OfOneClass(*(("no", "yes") if way == "model" else ("yes", "no"))), {}
    data = vm.Dataset(df, "y", features=["p"] if model else [], **roles)
    pred, proba = Context.of(data, None, model, 0, "yes", threshold).predictions.raw()
    return (pred == "yes")[:n], proba[:n, 1]

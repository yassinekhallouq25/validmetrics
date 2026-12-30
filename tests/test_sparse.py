"""A sparse column says the same as a dense one, to every check, whatever pandas calls a gap in it.

The CI runs this with pandas 1.5, 2 and 3, which store and count such columns in different ways.
"""

import runpy
import tracemalloc
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import validmetrics as vm
from validmetrics.suites import SUITES

FEATURES = ["amount", "rare", "flag", "count"]
ROLES = {
    "classes": dict(label="y", proba="p", datetime="when", index="id"),
    "amounts": dict(label="cost", prediction="guess", datetime="when", index="id"),
    "model": dict(label="y", datetime="when", index="id"),
}
# The columns to store sparsely, with the value that is left out of the storage.
WAYS = {
    "zeros left out": dict(amount=0.0, rare=0.0, flag=False, count=0),
    "gaps left out": dict(amount=np.nan, rare=np.nan),
    "another value left out": dict(amount=-1.0, rare=1.0, flag=True, count=1),
    "one column": dict(rare=0.0),
    "labels and predictions": dict(y=0, p=0.0, cost=0.0, guess=0.0),
    "labels with a gap left out": dict(y=np.nan, cost=np.nan),
    "the whole table": dict(
        amount=0.0, rare=np.nan, flag=False, count=0, y=0, p=0.0, cost=0.0, guess=np.nan, id=0
    ),
}


@lru_cache(maxsize=None)
def table(seed: int, gaps: float, label_gaps: bool) -> pd.DataFrame:
    rng, n = np.random.default_rng(seed), 600
    df = pd.DataFrame(
        {
            "amount": np.where(rng.random(n) < 0.4, rng.normal(size=n).round(3), 0.0),
            "rare": rng.poisson(0.4, n).astype(float),
            "flag": rng.random(n) < 0.2,
            "count": rng.poisson(0.5, n),
        }
    )
    score = 2 * df["amount"] + df["count"] + df["flag"] - 0.6
    df["rare"] = df["rare"].mask(rng.random(n) < gaps)
    df["y"] = (score + rng.normal(0, 0.7, n) > 0).astype(int)
    df["p"] = 1 / (1 + np.exp(-2 * score))
    df["cost"], df["guess"] = (score + rng.normal(0, 0.3, n)).clip(0), score.clip(0)
    if label_gaps:
        lost = rng.random(n) < 0.1
        df["y"], df["cost"] = df["y"].astype(float).mask(lost), df["cost"].mask(lost)
    days = pd.to_timedelta(np.arange(n) // 6 + 100 * (seed == 1), unit="D")
    df["when"], df["id"] = pd.Timestamp("2026-01-01") + days, np.arange(n) + n * seed
    return df


def sparse(df: pd.DataFrame, way: dict) -> pd.DataFrame:
    return df.assign(
        **{c: pd.arrays.SparseArray(df[c].to_numpy(), fill_value=v) for c, v in way.items()}
    )


class Model:
    classes_ = np.array([0, 1])

    def __init__(self):
        df = table(3, 0.0, False)
        self.inner = LogisticRegression().fit(self.plain(df), df["y"])

    @staticmethod
    def plain(X):
        return np.column_stack([np.asarray(X[c], dtype=float) for c in ("amount", "flag", "count")])

    def predict_proba(self, X):
        return self.inner.predict_proba(self.plain(X))

    def predict(self, X):
        return self.inner.predict(self.plain(X))


def told(roles: str, way: dict, label_gaps: bool) -> dict:
    """{check: what it said}, for all checks that need no settings."""
    sides = [table(1, 0.3, label_gaps), table(2, 0.02, label_gaps)]
    now, old = (
        vm.Dataset(sparse(df, way), features=FEATURES, **ROLES[roles], trained_on=None)
        for df in sides
    )
    model = Model() if roles == "model" else None
    checks = {c.key: c for suite in SUITES.values() for c in suite().checks}
    checks.pop("PredictionSpeed")  # a matter of time
    report = vm.Suite("all", [*checks.values()]).run(now, old, model)
    report.to_html()  # has to work as well
    return {r.key: (r.status, r.summary, r.metrics) for r in report.results}


dense = lru_cache(maxsize=None)(lambda roles, label_gaps: told(roles, {}, label_gaps))


@pytest.mark.parametrize("roles", ROLES)
@pytest.mark.parametrize("way", WAYS)
def test_every_check_reads_sparse_columns_like_dense_ones(roles, way):
    label_gaps = way == "labels with a gap left out"
    want, got = dense(roles, label_gaps), told(roles, WAYS[way], label_gaps)
    assert want.keys() == got.keys() and len(want) > 40
    for check, (status, summary, metrics) in want.items():
        assert got[check][:2] == (status, summary), check
        assert got[check][2] == pytest.approx(metrics, nan_ok=True), check


def test_a_model_gets_the_columns_as_you_gave_them():
    df = sparse(table(1, 0.0, False), WAYS["zeros left out"])
    data = vm.Dataset(df, features=FEATURES, **ROLES["model"])
    assert not any(isinstance(kind, pd.SparseDtype) for kind in data.df.dtypes)
    assert (data.given.dtypes == df.dtypes).all()
    assert (data.df.dtypes[FEATURES] == table(1, 0.0, False).dtypes[FEATURES]).all()


@pytest.mark.parametrize("fill", [0.0, np.nan, 1.0])
def test_gaps_in_sparse_columns_are_counted(fill):
    """With pandas 2, a column that is 60% missing was told as 100%, and 0 of its rows had a gap."""
    v = np.array([np.nan] * 6 + [0, 0, 1, 2] * 1) if fill != 1 else np.array([np.nan] * 6 + [1] * 4)
    df = pd.DataFrame({"x": np.tile(v, 30), "z": np.arange(300.0)})
    res = vm.MissingValues().run(sparse(df, {"x": fill}))
    want = vm.MissingValues().run(df)
    assert res.metrics == want.metrics and res.metrics["rows_with_missing"] == 0.6


@pytest.mark.parametrize("fill", [0, np.nan])
def test_a_table_of_nothing_but_sparse_columns(fill):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.poisson(0.3, (400, 5)), columns=list("abcde")).astype(float)
    df = df.mask(rng.random(df.shape) < 0.1)
    all_sparse = sparse(df, dict.fromkeys(df, fill))
    for suite in SUITES.values():
        a, b = (suite().run(d.iloc[:200], d.iloc[200:]) for d in (df, all_sparse))
        assert [(r.key, r.status, r.summary) for r in a.results] == [
            (r.key, r.status, r.summary) for r in b.results
        ]


def test_checks_with_settings_of_their_own_read_sparse_columns():
    way = {**WAYS["zeros left out"], "y": 0, "p": 0.0}
    checks = {
        "groups": lambda: vm.GroupFairness("flag"),
        "by group": lambda: vm.GroupBy(vm.ClassificationQuality(), "count"),
        "rules": lambda: vm.RowRules({"count": vm.rules.in_list([0, 1])}),
        "size": lambda: vm.BatchSize(),
        "dates": lambda: vm.BatchDates(),
    }
    for name, make in checks.items():
        found = []
        for stored in ({}, way):
            sides = (sparse(table(k, 0.1, False), stored) for k in (1, 2))
            now, old = (vm.Dataset(d, features=FEATURES, **ROLES["classes"]) for d in sides)
            found.append(make().run(now, old))
        a, b = found
        assert (a.status, a.summary) == (b.status, b.summary) and a.status != "error", name
        assert a.metrics == pytest.approx(b.metrics, nan_ok=True), name


def test_a_dataset_takes_one_dense_copy_and_leaves_your_table_as_it_is():
    """As the guide says about memory. pandas before 3 needs another one for a moment."""
    cells = np.random.default_rng(0).random((5000, 100))
    df = pd.DataFrame(np.where(cells < 0.01, cells, 0.0)).add_prefix("w")
    df = df.astype(pd.SparseDtype(float, 0.0))
    size, dense = df.memory_usage().sum(), 5000 * 100 * 8
    tracemalloc.start()
    data = vm.Dataset(df)
    left, most = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert dense <= left < 1.2 * dense and most < 2.4 * dense
    assert data.given is df and df.memory_usage().sum() == size < dense / 20


def test_the_memory_benchmark(capsys):
    path = Path(__file__).parents[1] / "examples" / "memory.py"
    runpy.run_path(str(path))["main"](300, 5)
    head, line = capsys.readouterr().out.splitlines()
    assert "integrity_suite" in head and line.split()[0] == "5" and "seconds" in line

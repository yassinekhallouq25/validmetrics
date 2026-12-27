"""Datasets, and the roles of their columns."""

import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame, frame01


def test_dataset_rejects_bad_input():
    with pytest.raises(ValueError, match="not found"):
        vm.Dataset(frame01(), "missing")
    with pytest.raises(ValueError, match="empty"):
        vm.Dataset(frame01().head(0))
    with pytest.raises(TypeError):
        vm.Dataset([1, 2])


def test_a_column_has_one_role():
    """A model that is compared with itself, or that is given the answer, looks perfect."""
    df = frame01().assign(p=0.5, q=0.5, when=pd.Timestamp("2026-01-01"))
    for wrong, message in (
        (dict(prediction="y"), "'y' can't be both the label and the prediction"),
        (dict(proba="y"), "'y' can't be both the label and a probability"),
        (dict(prediction="p", proba="p"), "Leave out prediction="),
        (dict(proba=["p", "p"]), "'p' can't be both a probability and a probability"),
        (dict(datetime="y"), "'y' can't be both the label and the datetime"),
        (dict(features=["a", "y"]), "'y' is the label, so it can't be a feature too"),
        (dict(prediction="p", features=["a", "p"]), "'p' is the prediction"),
        (dict(features=["a", "b", "a"]), r"more than once: \['a'\]"),
    ):
        with pytest.raises(ValueError, match=message):
            vm.Dataset(df, "y", **wrong)
    vm.Dataset(df, "y", proba=["p", "q"], datetime="when", index="when")  # rows named by their time


def test_the_wrong_way_round_gets_a_warning():
    train, test = ds(frame(seed=1), name="Train"), ds(frame(seed=2), name="test.csv")
    with pytest.warns(UserWarning, match=r"run\(test, train\)"):
        vm.split_suite().run(train, test)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vm.split_suite().run(test, train)


def test_how_a_number_is_stored_makes_no_difference():
    """A database sends Decimal, and a table with None in place of gaps holds Python objects."""
    df, before = frame01(800, seed=1), frame01(1500, seed=2)
    df.loc[:19, "a"], df.loc[20:119, "b"] = 900.0, -999.0

    def found(change):
        sides = (ds(d.assign(**{c: change(d[c]) for c in ("a", "b")})) for d in (df, before))
        rep = vm.full_suite().run(*sides)
        return {r.id: (r.status, r.summary) for r in rep.results}

    plain = found(lambda s: s)
    assert plain["OutOfRange"][0] == "fail" and plain["HiddenMissing"][0] == "warn"
    assert found(lambda s: s.astype(object)) == plain
    assert found(lambda s: s.map(lambda v: Decimal(repr(v)))) == plain


def test_a_label_from_a_database_can_be_an_amount():
    df = frame01(600).assign(y=lambda d: d["a"].map(lambda v: Decimal(f"{v:.2f}")))
    rep = vm.integrity_suite().run(ds(df))
    assert rep.meta["task"] == "regression" and rep.counts["error"] == 0


def test_a_model_gets_the_table_as_you_gave_it():
    seen = set()

    class Asks:
        classes_ = np.array([0, 1])

        def predict(self, X):
            seen.add((X["c"].dtype, X["d"].dtype, type(X["d"].iloc[0])))
            return (X["a"] > 0).astype(int)

    df = frame01(300).assign(c=lambda d: d["c"].astype("category"), d=[Decimal("1.5")] * 300)
    models = vm.ModelComparison({"one": Asks(), "two": Asks()})
    rep = (vm.performance_suite() + models).run(ds(df), ds(df), Asks())
    assert rep.counts["error"] == 0 and rep["FeatureImportance"].status == "info"
    assert seen == {(df["c"].dtype, np.dtype(object), Decimal)}


@pytest.mark.parametrize("side", ["current", "reference"])
def test_one_gap_in_a_column_of_zeros_and_ones_changes_nothing(side):
    sides = {
        k: frame01(800, seed=i).assign(k=lambda d: (d["b"] > 0).astype(int))
        for i, k in enumerate(("current", "reference"))
    }
    before = vm.full_suite().run(*map(ds, sides.values()))
    sides[side].loc[3, "k"] = None
    after = vm.full_suite().run(*map(ds, sides.values()))
    assert [r.status for r in after.results] == [r.status for r in before.results], after

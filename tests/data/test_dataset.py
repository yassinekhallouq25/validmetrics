"""Datasets, and the roles of their columns."""

import warnings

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

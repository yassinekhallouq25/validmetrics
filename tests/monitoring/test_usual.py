"""How much a normal batch differs, learned from the reference."""

import math
import warnings

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import weekly
from validmetrics.monitoring.usual import FEWEST, _rounded


def seasons(first, weeks, warmer=0.0, **changes):
    """Weeks in which nothing is wrong. The weather is another one in each, and a is not."""
    every = []
    for w in range(first, first + weeks):
        weather = np.random.default_rng(w).normal(warmer, 2)
        df = weekly(w, 300)
        noise = np.random.default_rng(w + 500).normal(0, 0.3, 300)
        every.append(df.assign(weather=weather + noise, **changes))
    return pd.concat(every, ignore_index=True)


def monitor(tmp_path, every, **settings):
    train = vm.Dataset(seasons(0, 12), "y", datetime="when", name="Train")
    suite = vm.Suite("Monitoring", [vm.FeatureDrift(), vm.MultivariateDrift(), vm.OutOfRange()])
    ref = vm.Reference(train, every=every)
    return vm.Monitor(ref, history=tmp_path / str(every), suite=suite, **settings)


def test_a_week_that_differs_as_much_as_any_other_is_no_alert(tmp_path):
    knows, does_not = (monitor(tmp_path, every) for every in ("7D", None))
    found = {True: [], False: []}
    for w in range(12, 18):
        batch = seasons(w, 1)
        found[True] += knows.check(batch).alerts
        found[False] += does_not.check(batch).alerts
    assert found[True] == [] and found[False]


def test_a_change_of_what_is_usually_stable_still_counts(tmp_path):
    watched = monitor(tmp_path, "7D")
    batch = seasons(12, 1)
    drift = watched.check(batch.assign(a=batch["a"] + 1)).report["FeatureDrift"]
    assert [c.column for c in drift.data["columns"] if c.drift.drifted] == ["a"]
    assert drift.status == "warn"  # one of four features
    hot = watched.check(seasons(13, 1, warmer=40)).report["FeatureDrift"]
    assert "The strongest is weather" in hot.summary


def test_a_reference_remembers_what_is_usual(tmp_path):
    train = vm.Dataset(seasons(0, 6), "y", datetime="when")
    ref = vm.Reference(train, every="7D")
    assert ref.usual["FeatureDrift"]["strength.weather"][1] > 2
    assert "drifted_share" not in ref.usual["FeatureDrift"]  # it would give way twice
    assert vm.Reference.load(ref.save(tmp_path / "r")).usual == ref.usual
    few = vm.Dataset(seasons(0, FEWEST - 1), "y", datetime="when")
    assert vm.Reference(few, every="7D").usual == {}
    assert vm.Reference(train.df, every="7D").usual == {}  # nobody said which column has the dates


def test_a_reference_that_does_not_know_says_so(tmp_path):
    train = vm.Dataset(seasons(0, 6), "y", datetime="when")
    with pytest.warns(UserWarning, match='every="7D"'):
        vm.Monitor(vm.Reference(train), history=tmp_path, every="7D")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vm.Monitor(vm.Reference(train, every="7D"), history=tmp_path, every="7D")
        vm.Monitor(vm.Reference(train), history=tmp_path)


@pytest.mark.parametrize(
    "value, down, up",
    [(0.9998, 0.99, 1.0), (0.596, 0.59, 0.6), (16.5, 16, 17), (0, 0, 0), (0.3, 0.3, 0.3)],
)
def test_no_decimal_decides(value, down, up):
    assert _rounded(value, math.floor) == down and _rounded(value, math.ceil) == up

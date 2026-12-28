"""Columns as the small trees get them."""

import re

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds
from validmetrics.calc.encode import Unit, encode

rng = np.random.default_rng(0)
PLAIN = {
    "normal": rng.normal(40, 10, 500),
    "share": rng.random(500),
    "year": rng.integers(1990, 2026, 500),
    "income": rng.lognormal(10, 1, 500),
    "mostly 0": np.where(rng.random(500) < 0.7, 0, rng.exponential(5, 500)),
    "with 1.8e308": np.append(rng.normal(size=499), np.finfo(float).max),
    "one value": np.full(500, 1e-9),
}
ODD = {
    "metres of something tiny": rng.normal(4e-6, 1e-6, 500),
    "an ID": 20240000000 + rng.permutation(500),
    "seconds since 1970": 1.7e9 + rng.random(500) * 60,
    "far too large": rng.normal(size=500) * 1e200,
}


@pytest.mark.parametrize("name", PLAIN)
def test_ordinary_columns_stay_as_they_are(name):
    v = PLAIN[name].astype(float)
    assert Unit.of(v) == Unit()
    coded = encode(pd.DataFrame({"x": v}), {"x": "num"})[0]
    assert coded.equals(pd.Series(np.clip(v, None, 1e37)))


@pytest.mark.parametrize("name", ODD)
def test_a_tree_can_tell_the_numbers_apart(name):
    v = ODD[name].astype(float)
    unit = Unit.of(v)
    coded = unit.put(v)
    assert np.diff(np.unique(coded.astype("float32"))).min() > 1e-7
    assert len(np.unique(coded.astype("float32"))) >= len(np.unique(v)) - 2
    assert (np.argsort(coded) == np.argsort(v)).all()
    assert unit.back(coded) == pytest.approx(v, rel=1e-12)


@pytest.mark.parametrize("start", [0, 20_240_000_000, 10**15])
def test_a_label_that_follows_the_id(start):
    place = np.random.default_rng(1).permutation(1000)
    df = pd.DataFrame({"id": start + place, "x": rng.normal(size=1000)})
    df["y"] = np.where(place > 400, "yes", "no")
    res = vm.IdentifierLeakage().run(ds(df, index="id"))
    assert res.status == "fail" and res.metrics["max_id_power"] > 0.95


@pytest.mark.parametrize("unit", [1, 1e-6, 1e-12])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_a_leak_and_a_weak_segment_in_small_units(unit, task):
    """Such as lengths in metres, of things that are a few micrometres long."""
    x, other = rng.random(2000), rng.normal(size=2000)
    df = pd.DataFrame({"a": x * unit, "b": other, "y": (x + other / 1000) * unit})
    wrong = x > 0.8
    df["p"] = df["y"] + np.where(wrong, rng.normal(size=2000), other / 100) * unit
    if task == "classification":
        df["y"] = np.where(x > 0.5, "yes", "no")
        df["p"] = np.where(wrong & (other > 0), "no", df["y"])
    data = ds(df, prediction="p", task=task)
    assert vm.LabelLeakage().run(data).status == "fail"
    res = vm.WeakSegments().run(data)
    assert res.status == "warn"
    start = float(re.search(r"\ba is (?:above|from) ([^ ,]+)", res.summary)[1])
    assert 0.78 * unit < start < unit  # the rule has the numbers of the column
    # The simple tree finds what the model misses, so it is no worse.
    assert vm.BaselineComparison().run(data, data).status == "fail"

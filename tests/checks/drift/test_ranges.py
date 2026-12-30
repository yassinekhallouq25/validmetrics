"""Values outside the known range."""

import numpy as np
import pandas as pd

import validmetrics as vm
from samples import ds, frame


def test_out_of_range():
    cur, ref = frame(seed=1), frame(seed=2)
    cur.loc[0, "a"] = ref["a"].max() + 0.1
    res = vm.OutOfRange().run(ds(cur), ds(ref))
    assert res.status == "pass" and res.metrics["outside_values"] > 0 and res.rows[0]
    assert res.summary.endswith(
        "just outside the known range, which is normal for data of this size."
    )
    inside = vm.OutOfRange().run(ds(ref.head(500)), ds(ref))
    assert inside.summary == "Numbers stay within the range of the reference."
    cur.loc[[1, 2], "a"] = [999.0, 640.0]  # too few to matter as a share
    res = vm.OutOfRange().run(ds(cur), ds(ref))
    assert res.status == "warn" and list(res.rows[res.rows].index) == [1, 2]
    assert res.summary == "2 values lie far outside the known range, such as 999 in a."
    cur.loc[:199, "a"] *= 1000  # another unit
    res = vm.OutOfRange().run(ds(cur), ds(ref))
    assert res.status == "fail" and list(res.features) == ["a"]


def test_a_narrow_range_has_two_different_ends():
    """Within one city, all latitudes are 48.9 in three digits."""
    rng = np.random.default_rng(0)
    old = pd.DataFrame({"lat": rng.uniform(48.86, 48.94, 500)})
    new = old.assign(lat=old["lat"].where(old.index > 99, 48.99))
    res = vm.OutOfRange().run(vm.Dataset(new), vm.Dataset(old))
    assert "known range of 48.86 to 48.94" in res.features["lat"][0][0]


def test_only_values_that_are_far_off_are_certainly_broken():
    """A hot summer leaves the range of a winter, and cents for euros leave it far behind."""
    rng = np.random.default_rng(0)
    winter = pd.DataFrame({"t": rng.uniform(0, 10, 2000)})
    for values, certain in ((winter["t"] + 3, False), (winter["t"] * 100, True)):
        res = vm.OutOfRange().run(pd.DataFrame({"t": values}), winter)
        assert (res.status, res.certain) == ("fail", certain)


def test_a_negative_age_is_out_of_range():
    rng = np.random.default_rng(0)
    old, now = (pd.DataFrame({"age": rng.integers(18, 80, 1000)}) for _ in range(2))
    assert vm.OutOfRange().run(now, old).status == "pass"
    now.loc[:19, "age"] *= -1
    res = vm.OutOfRange().run(now, old)
    assert res.status == "warn" and np.flatnonzero(res.rows).tolist() == list(range(20))

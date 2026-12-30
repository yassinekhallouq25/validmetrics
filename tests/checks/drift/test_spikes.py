"""One value that suddenly many rows have."""

import numpy as np
import pandas as pd

import validmetrics as vm


def heat(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"temp": rng.normal(20, 4, n).round(1), "stars": rng.integers(1, 6, n)})


def test_a_sensor_that_got_stuck():
    now, before = heat(seed=1), vm.Dataset(heat(seed=2))
    fine = vm.ValueSpikes().run(vm.Dataset(now), before)
    assert fine.status == "pass" and list(fine.left_out) == ["stars"]
    now.loc[100:199, "temp"] = 21.7
    res = vm.ValueSpikes().run(vm.Dataset(now), before)
    assert res.status == "warn" and list(res.features) == ["temp"] and "21.7" in res.summary
    assert set(range(100, 200)) <= set(np.flatnonzero(res.rows))


def test_what_was_common_before_is_no_news():
    now, old = heat(seed=1), heat(seed=2)
    for df in (now, old):
        df.loc[df.index % 5 == 0, "temp"] = 0.0
    assert vm.ValueSpikes().run(vm.Dataset(now), vm.Dataset(old)).status == "pass"
    alone = vm.ValueSpikes().run(vm.Dataset(now[["stars"]]), vm.Dataset(old[["stars"]]))
    assert alone.status == "skip"


def test_a_new_default_beside_a_common_value():
    now, old = heat(seed=1), heat(seed=2)
    for df in (now, old):
        df.loc[df.index % 3 == 0, "temp"] = 0.0
    now.loc[now.index % 20 == 1, "temp"] = 99.9
    now.loc[now.index % 20 == 2, "temp"] = 88.8
    res = vm.ValueSpikes().run(vm.Dataset(now), vm.Dataset(old))
    assert res.status == "warn" and ("99.9" in res.summary or "88.8" in res.summary)


def test_rows_that_share_a_measurement():
    """All flights of an hour have the same weather, and a week has few hours."""
    rng = np.random.default_rng(0)
    for hours in (24, 100):
        now = pd.DataFrame({"temp": np.repeat(rng.normal(20, 4, hours).round(1), 60)})
        old = pd.DataFrame({"temp": np.repeat(rng.normal(20, 4, 2000).round(1), 60)})
        assert vm.ValueSpikes().run(vm.Dataset(now), vm.Dataset(old)).status == "pass"


def test_small_batches_are_not_blamed():
    old = vm.Dataset(heat(5000, 99))
    found = [vm.ValueSpikes().run(vm.Dataset(heat(60, s)), old).status for s in range(40)]
    assert found.count("warn") <= 1


def test_every_value_is_looked_at():
    """0 rose more than -1, and hid it."""
    now, old = heat(seed=1), heat(seed=2)
    old.loc[:399, "temp"], now.loc[:999, "temp"], now.loc[1000:1199, "temp"] = 0.0, 0.0, -1.0
    res = vm.ValueSpikes().run(vm.Dataset(now), vm.Dataset(old))
    assert res.status == "warn" and res.metrics["spiked_columns"] == 1
    assert "-1" in res.summary and [r[1] for r in res.blocks[1]["rows"]] == ["0", "-1"]
    assert [i["label"] for i in res.blocks[0]["items"]] == ["0 in temp", "-1 in temp"]
    assert res.rows.sum() >= 1200

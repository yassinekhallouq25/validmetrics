"""Quality in each period."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame


def test_quality_over_time():
    df = frame(3000).assign(when=pd.date_range("2026-01-01", periods=3000, freq="h"))
    rng = np.random.default_rng(0)
    flip = np.where(df["y"] == "yes", "no", "yes")
    steady = df.assign(p=np.where(rng.random(3000) < 0.2, flip, df["y"]))
    ageing = df.assign(p=np.where(rng.random(3000) < np.linspace(0.05, 0.4, 3000), flip, df["y"]))
    kw = dict(datetime="when", prediction="p")
    assert vm.QualityOverTime().run(ds(steady, **kw)).status == "pass"
    res = vm.QualityOverTime().run(ds(ageing, **kw))
    assert res.status == "fail" and res.metrics["decline"] == pytest.approx(0.35 / 0.775, abs=0.12)


def test_periods_and_rows_that_do_not_count():
    df = frame(1000).assign(p=lambda d: d["y"], when=pd.date_range("2026-01-01", periods=1000))
    df = df.drop(index=range(500, 580))  # a period with only four rows
    df.loc[:9, "when"] = pd.NaT
    res = vm.QualityOverTime().run(ds(df, datetime="when", prediction="p"))
    assert res.status == "pass" and "10 rows have no date and don't count." in res.summary
    assert list(res.left_out.values()) == ["fewer than 20 rows"]
    assert len(res.blocks[0]["x_labels"]) == 11

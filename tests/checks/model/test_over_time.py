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
    df = df.drop(index=range(500, 580))  # a period with only seven rows
    df.loc[:9, "when"] = pd.NaT
    res = vm.QualityOverTime().run(ds(df, datetime="when", prediction="p"))
    assert res.status == "pass" and "10 rows have no date and don't count." in res.summary
    assert res.left_out == {"May 2027": "fewer than 20 rows, which only count for the trend"}
    places = [x for x, _ in res.blocks[0]["series"][0]["points"]]
    assert places == [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11]  # the seventh period has no point
    assert res.blocks[0]["x_labels"][6] == "May 2027" and len(res.blocks[0]["x_labels"]) == 12
    assert res.metrics["evaluated_rows"] == 910 and res.metrics["excluded_rows"] == 10
    assert res.metrics["charted_rows"] == 903


def test_rows_of_a_short_period_count_for_the_trend():
    """All mistakes are in a last period with too few rows for a point in the chart."""
    days = pd.to_datetime(["2026-01-01"] * 40 + ["2026-02-01"] * 40 + ["2026-03-01"] * 19)
    df = pd.DataFrame({"a": range(99), "y": 1, "p": [1] * 80 + [0] * 19, "when": days})
    data = ds(df, datetime="when", prediction="p", task="classification")
    res = vm.QualityOverTime(periods=3).run(data)
    assert res.status == "fail" and res.metrics["lowest_period"] == 1
    assert (res.metrics["evaluated_rows"], res.metrics["excluded_rows"]) == (99, 0)
    assert res.metrics["charted_rows"] == 80 and res.metrics["coverage"] == 2 / 3
    assert "(fewer than 20 rows, which only count for the trend)." in res.summary


@pytest.mark.parametrize("lacks", ["predictions", "labels", "rows"])
def test_the_part_of_the_data_that_was_not_checked(lacks):
    """The model was right three times out of four in the first half, and nobody knows about the
    other one."""
    df = in_order(p=lambda d: d["y"].where(d["x"] % 4 > 0, "c"))
    df = df.astype({"y": object, "p": object})
    first, check = df["x"] < 600, vm.QualityOverTime(periods=4)
    alone = check.run(ds(df[first], datetime="when", prediction="p"))
    if lacks == "rows":  # nor does anything say that there should be some
        df = df[first | (df["x"] >= 900)]
    else:
        column = {"predictions": "p", "labels": "y"}[lacks]
        df[column] = df[column].where(first)
    res = check.run(ds(df, datetime="when", prediction="p"))
    chart = res.blocks[0]
    places = [x for x, _ in chart["series"][0]["points"]]
    if lacks == "predictions":
        assert res.left_out == {"25 Jan": "no predictions", "07 Feb": "no predictions"}
        assert chart["x_labels"] == ["01 Jan", "13 Jan", "25 Jan", "07 Feb"] and places == [0, 1]
    elif lacks == "labels":
        assert res.left_out == {"after 2026-01-25 23:00": "no labels"} and places == [0, 1, 2, 3]
    else:
        assert not res.left_out and places == [0, 1, 3] and len(chart["x_labels"]) == 4
    assert res.metrics["coverage"] == {"predictions": 1 / 2, "labels": 4 / 5, "rows": 1}[lacks]
    for name in ("decline", "trend") if lacks != "rows" else ():
        assert res.metrics[name] == alone.metrics[name]  # the line ends where the answers do


def test_a_few_rows_without_a_label_at_the_end_are_no_period():
    df = in_order(p=lambda d: d["y"]).astype({"y": object})
    df["y"] = df["y"].where((df["x"] < 1185) & (df["x"] % 7 > 0))
    res = vm.QualityOverTime().run(ds(df, datetime="when", prediction="p"))
    assert res.status == "pass" and res.left_out == {} and res.metrics["label_coverage"] < 0.86


def in_order(n=1200, **columns):
    """One row each hour, with a label for each."""
    df = pd.DataFrame({"x": range(n), "when": pd.date_range("2026-01-01", periods=n, freq="60min")})
    return df.assign(y=["a", "b"] * (n // 2)).assign(**columns)


def test_a_change_of_accuracy_is_told_in_points():
    df = in_order()
    df["p"] = df["y"].where(df["x"] < 600, "c")
    res = vm.QualityOverTime().run(ds(df, datetime="when", prediction="p"))
    assert res.status == "fail" and res.summary.startswith(
        "Accuracy gets worse over time: 100% in the first period and 0% in the last, which is "
        "100 percentage points less."
    )
    found = res.metrics
    assert (found["first_period"], found["last_period"]) == (1, 0)
    assert found["change"] == found["relative_change"] == found["trend"] == -1
    assert found["decline"] == 1  # a line leaves the scale here, and nothing is less than 0%


def test_a_change_of_errors_is_told_as_a_share():
    df = in_order(y=lambda d: d["x"] * 1.5, p=lambda d: d["x"] * 1.5 + 1 + d["x"] // 100)
    res = vm.QualityOverTime().run(ds(df, datetime="when", prediction="p", task="regression"))
    assert "error gets worse over time: 1 in the first period and 12 in the last" in res.summary
    assert "which is 1100% more." in res.summary and res.metrics["relative_change"] == 11
    assert res.metrics["trend"] == pytest.approx(12, abs=0.1)
    free = df.assign(p=df["y"] + df["x"] // 100)  # nothing was wrong at first
    res = vm.QualityOverTime().run(ds(free, datetime="when", prediction="p", task="regression"))
    assert "0 in the first period and 11 in the last, which is 11 more." in res.summary
    limited = vm.QualityOverTime().expect("relative_change", vm.lt(1))
    res = limited.run(ds(free, datetime="when", prediction="p", task="regression"))
    assert "because the first period is at zero" in res.summary


def test_a_trend_that_the_first_and_the_last_period_do_not_show():
    """Only these two are the other way round."""
    df = in_order()
    right = df["x"].between(100, 599) | (df["x"] >= 1100)
    res = vm.QualityOverTime().run(
        ds(df.assign(p=df["y"].where(right, "c")), datetime="when", prediction="p")
    )
    assert res.status == "fail" and res.metrics["change"] == 1 and res.metrics["trend"] < -0.3
    line = "percentage points along a line fitted to all rows."
    assert line in res.summary and "first period" not in res.summary

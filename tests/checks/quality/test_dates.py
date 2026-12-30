"""Dates that are missing, or that can't have happened yet."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm

START = pd.Timestamp("2024-01-01")


def dated(when, **columns):
    return vm.Dataset(pd.DataFrame({"when": when, **columns}), datetime="when")


def spread(n=3000, within=200, seed=0):
    return START + pd.to_timedelta(np.random.default_rng(seed).uniform(0, within, n), unit="D")


def test_weeks_without_a_row():
    when = pd.Series(spread())
    assert vm.DateGaps().run(dated(when)).status == "pass"
    lost = when[(when < "2024-03-01") | (when >= "2024-03-22")].reset_index(drop=True)
    res = vm.DateGaps().run(dated(lost))
    assert res.status == "warn" and res.metrics["date_gaps"] == 1
    assert res.summary == "No row is from 2024-03-01 to 2024-03-21, which is 21 days."


@pytest.mark.parametrize("freq", ["B", "W", "MS", "D"])
def test_a_usual_rhythm_is_no_gap(freq):
    """Weekends, and tables with a row a week or a month."""
    assert vm.DateGaps().run(dated(pd.date_range(START, periods=120, freq=freq))).status == "pass"


@pytest.mark.parametrize("seed", range(5))
def test_random_dates_leave_pauses(seed):
    """With 80 rows in a year, some are weeks apart."""
    assert vm.DateGaps().run(dated(spread(80, 365, seed))).status == "pass"


def test_hours_of_a_few_days():
    when = pd.Series(pd.date_range(START, periods=5000, freq="min"))
    night, once = when.dt.hour < 5, (when >= "2024-01-02 09:00") & (when < "2024-01-03 09:00")
    open_hours = when[~night].reset_index(drop=True)  # closed every night
    assert vm.DateGaps().run(dated(open_hours)).status == "pass"
    lost = when[~night & ~once]
    assert vm.DateGaps().run(dated(when)).status == "pass"
    res = vm.DateGaps().run(dated(lost.reset_index(drop=True)))
    assert res.status == "warn" and "2024-01-02 09:00" in res.summary
    assert vm.DateGaps().run(dated(when[:20])).status == "skip"
    at_once = pd.Series(pd.date_range(START, periods=400, freq="s"))
    assert vm.DateGaps().run(dated(at_once)).status == "skip"


def test_a_few_dates_in_the_future():
    now = pd.Timestamp.now().normalize()
    born = pd.Series(now - pd.to_timedelta(np.arange(1000) * 9 + 400, unit="D"))
    data = pd.DataFrame({"born": born, "a": np.arange(1000.0)})
    assert vm.FutureDates().run(vm.Dataset(data)).status == "pass"
    data.loc[[3, 7], "born"] = now + pd.Timedelta(9000, "D")
    res = vm.FutureDates().run(vm.Dataset(data))
    assert res.status == "warn" and res.metrics["future_dates"] == 2 and "born" in res.features
    assert list(np.flatnonzero(res.rows)) == [3, 7]
    ends = now + pd.Series(pd.to_timedelta(np.arange(1000) - 970, unit="D"))  # of contracts
    assert vm.FutureDates().run(vm.Dataset(data.assign(born=ends))).status == "pass"
    assert vm.FutureDates().run(vm.Dataset(data[["a"]])).status == "skip"

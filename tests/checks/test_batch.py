"""Did a batch arrive as it should?"""

import pandas as pd
import pytest

import validmetrics as vm
from samples import frame01, weekly

USUAL = [1000, 1100, 900, 1050]


@pytest.mark.parametrize(
    "rows, usual, status",
    [
        (950, USUAL, "pass"),
        (400, USUAL, "warn"),
        (150, USUAL, "fail"),
        (2500, USUAL, "warn"),
        (300, [1000, 1100, 300, 1050, 290], "pass"),  # as small as every weekend
        (300, USUAL[:2], "pass"),  # two batches don't say what is usual
        (30, [], "warn"),  # too few for any check
    ],
)
def test_batch_size(rows, usual, status):
    res = vm.BatchSize(usual).run(frame01(rows))
    assert res.status == status, res
    assert bool(res.blocks) == (len(usual) >= 3)
    assert res.certain


def test_batch_size_offers_a_limit_that_lets_it_pass():
    check, df = vm.BatchSize(USUAL), frame01(150)
    ns = {"check": check, "vm": vm}
    exec(check.run(df).accept, ns)
    assert check.run(df).status == "pass"


@pytest.mark.parametrize(
    "settings, status, said",
    [
        (dict(previous="2026-01-11", every="7D"), "pass", "The newest row"),
        (dict(previous="2026-01-04", every="7D"), "warn", "One may be missing"),
        (dict(previous="2026-01-04"), "pass", "The newest row"),  # who knows how often they come
        (dict(previous="2026-01-20", every="7D"), "fail", "nothing here is new"),
        (dict(at="2026-01-20", every="7D"), "pass", "The newest row"),
        (dict(at="2026-02-10", every="7D"), "fail", "The newest row"),
    ],
)
def test_batch_dates(settings, status, said):
    res = vm.BatchDates(**settings).run(vm.Dataset(weekly(1), "y", datetime="when"))
    assert res.status == status and said in res.summary, res


def test_batch_dates_need_a_date_and_something_to_compare_it_with():
    df = weekly(1)
    assert vm.BatchDates(previous="2026-01-01").run(vm.Dataset(df, "y")).status == "skip"
    assert vm.BatchDates().run(vm.Dataset(df, "y", datetime="when")).status == "n/a"
    gone = vm.Dataset(df.assign(when=pd.NaT), "y", datetime="when")
    assert vm.BatchDates(previous="2026-01-01").run(gone).summary == "No row has a date"
    with pytest.raises(ValueError, match="length of time"):
        vm.BatchDates(previous="2026-01-01", every="7")


def test_future_dates_do_not_mask_stale_rows():
    def run(days):
        ds = vm.Dataset(pd.DataFrame({"when": days, "x": range(len(days))}), datetime="when")
        return vm.BatchDates(previous="2024-12-31", every="1D", at="2025-01-02").run(ds)

    mixed = run(["2025-01-01", "2099-01-01"])
    assert mixed.status == "warn" and mixed.metrics["since_last"] == 1
    assert "future" in mixed.summary and "missing between" not in mixed.summary
    assert run(["2099-01-01"]).status == "fail"


def hours(*ahead, zone=None):
    """Rows of a batch for 10 o'clock, and of the hours after it."""
    when = [pd.Timestamp("2026-06-01 10:00", tz=zone) + pd.Timedelta(hours=h) for h in ahead]
    return vm.Dataset(pd.DataFrame({"when": when, "x": range(len(when))}), datetime="when")


@pytest.mark.parametrize("zone", [None, "UTC", "Asia/Tokyo"])
def test_rows_ahead_of_a_batch_that_comes_every_hour(zone):
    """A clock can be a little wrong. Without a time zone, 10 o'clock can be 14 hours from here."""
    at = pd.Timestamp("2026-06-01 10:00", tz=zone)
    check = vm.BatchDates(previous=at - pd.Timedelta("1h"), every="1h", at=at)
    fine = check.run(hours(-0.5, 0, 1.9, zone=zone))
    assert fine.status == "warn" and fine.metrics["future_rows"] == 0
    assert "newest row is from 01 Jun 2026 11:54." in fine.summary
    assert "The batch before ended on 01 Jun 2026 09:00." in fine.summary
    assert "ahead of this batch period" in fine.summary and "missing between" not in fine.summary
    evening = check.run(hours(-0.5, 0, 12, zone=zone))
    if zone is None:
        assert "The newest row is from 01 Jun 2026 22:00." in evening.summary
        assert evening.metrics["future_rows"] == 0
        assert check.run(hours(0, 26)).metrics["future_rows"] == 1
    else:
        assert "The newest row is from 01 Jun 2026 10:00. Left out: 1 row" in evening.summary
        assert evening.status == "warn" and evening.metrics["since_last"] == 1
        assert check.run(hours(12, zone=zone)).status == "fail"
    # Batches of a day have a day of room with a time zone too.
    daily = vm.BatchDates(previous=at - pd.Timedelta("1D"), every="1D", at=at)
    assert daily.run(hours(0, 47, zone=zone)).metrics["future_rows"] == 0
    assert daily.run(hours(0, 49, zone=zone)).metrics["future_rows"] == 1


@pytest.mark.parametrize(
    "at, every",
    [
        ("2026-06-01", "7D"),
        ("2026-06-07", "7D"),
        ("2026-06-08", "7D"),
        ("2026-06-01", None),  # nobody knows how long the period is
        ("2026-05-31", None),
    ],
)
def test_a_batch_can_be_called_by_any_day_of_its_period(at, every):
    """A scheduler often gives the first day of a week, and its rows go up to the last one."""
    when = pd.date_range("2026-06-01", periods=7 * 24, freq="60min")
    week = vm.Dataset(pd.DataFrame({"when": when, "x": range(len(when))}), datetime="when")
    res = vm.BatchDates(previous="2026-05-31 23:00", every=every, at=at).run(week)
    assert res.status == "pass" and res.metrics["future_rows"] == 0
    assert res.summary == "The newest row is from 07 Jun 2026."

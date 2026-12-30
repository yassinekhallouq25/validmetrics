"""Dates that are missing, or that can't have happened yet."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import block
from validmetrics.checks.shared.timeline import timeline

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


@pytest.mark.parametrize("many", [1, 5, 6, 50, 100])
def test_a_limit_of_yours_counts_all_future_dates(many):
    """The check leaves alone what seems to be planned. Your limit doesn't."""
    now = pd.Timestamp.now().normalize()
    when = pd.Series(now - pd.to_timedelta(np.arange(100) * 5 + 9, unit="D"))
    when[:many] = now + pd.Timedelta(3000, "D")
    data = vm.Dataset(pd.DataFrame({"when": when, "a": range(100)}))
    res = vm.FutureDates().run(data)
    assert res.metrics["future_dates"] == many and str(many) in res.summary
    assert res.metrics["odd_future_dates"] == (many if many <= 5 else 0)
    strict = vm.FutureDates().expect("future_dates", vm.eq(0)).run(data)
    assert strict.status == "fail" and strict.rows.sum() == many


@pytest.mark.parametrize("zone", [None, "Asia/Tokyo", "America/New_York", "Europe/Paris"])
def test_a_gap_has_the_dates_of_its_own_calendar(zone):
    when = pd.Series(pd.date_range("2024-01-01", "2024-06-30", freq="h", tz=zone))
    first, after = pd.Timestamp("2024-03-01", tz=zone), pd.Timestamp("2024-03-31", tz=zone)
    res = vm.DateGaps().run(dated(when[(when < first) | (when >= after)].reset_index(drop=True)))
    assert res.summary == "No row is from 2024-03-01 to 2024-03-30, which is 30 days."


def test_how_often_a_row_has_to_come():
    when = pd.Series(pd.date_range("2024-01-01", periods=30, freq="D")).drop([10, 20, 21])
    data = dated(when.reset_index(drop=True))
    assert vm.DateGaps().run(data).status == "skip"  # too few to learn from
    res = vm.DateGaps(every="1D").run(data)
    assert res.status == "warn" and res.metrics["date_gaps"] == 2
    assert res.metrics["longest_gap"] == 3 and "from 2024-01-20" in res.summary
    assert res.summary.startswith("2 pauses are longer than 1 day 12 hours, 1.5 times 1D.")
    assert "The longest is 3 days, from" in res.summary
    assert vm.DateGaps(every="7D").run(data).status == "pass"
    with pytest.raises(ValueError, match="length of time"):
        vm.DateGaps(every=7)


def test_rows_that_come_a_little_late_are_told_with_their_pause():
    """89 minutes are fine for a job that runs every hour, and they are not one hour."""
    when = pd.Series(pd.date_range("2026-01-01", periods=60, freq="89min"))
    res = vm.DateGaps(every="1h").run(dated(when))
    assert res.status == "pass" and res.metrics["longest_gap"] == pytest.approx(89 / 1440)
    assert res.summary == (
        "The longest pause between two dates is 1 hour 29 minutes. Up to 1 hour 30 minutes, 1.5 "
        "times 1h, counts as on time."
    )
    late = pd.Series(pd.date_range("2026-01-01", periods=60, freq="91min"))
    res = vm.DateGaps(every="1h").run(dated(late))
    assert res.status == "warn" and "The longest is 1 hour 31 minutes" in res.summary


def test_day_and_month_that_changed_places():
    """What happens to 03/02/2024 when a program expects the month first."""
    when = pd.Series(START + pd.to_timedelta(np.arange(900) % 90, unit="D"))
    assert vm.DateGaps().run(dated(when)).metrics["swapped_dates"] == 0
    wrong = pd.Series([d.replace(day=d.month, month=d.day) if d.day <= 12 else d for d in when])
    res = vm.DateGaps().run(dated(wrong))
    assert res.status == "warn" and res.metrics["swapped_dates"] > 200
    assert "changed places" in res.summary and block(res, "Rows in each")
    whole_year = pd.Series(START + pd.to_timedelta(np.arange(900) % 366, unit="D"))
    assert vm.DateGaps().run(dated(whole_year)).metrics["swapped_dates"] == 0


@pytest.mark.parametrize(
    "size, unit, word",
    [(20, "h", "hour"), (50, "D", "day"), (300, "D", "week"), (1200, "D", "month"),
     (5000, "D", "quarter"), (15000, "D", "year")],
)  # fmt: skip
def test_the_rows_over_time_are_drawn(size, unit, word):
    when = pd.Series(START + pd.to_timedelta(np.linspace(0, size, 2000).astype(int), unit=unit))
    chart = timeline({"current": when})
    points = chart["series"][0]["points"]
    assert chart["title"] == f"Rows in each {word}" and len(chart["x_labels"]) <= 70
    assert sum(n for _, n in points) == 2000
    when[0] = pd.Timestamp("1970-01-01")  # one odd date does not squeeze all others
    assert timeline({"current": when.dt.tz_localize("UTC")})["title"] == f"Rows in each {word}"
    assert timeline({"current": when[:0]}) is None


def keys(when):
    """Dates as numbers such as 20240131, as a data warehouse keeps them."""
    return pd.Series(when).dt.strftime("%Y%m%d").astype(int)


def test_numbers_that_are_dates_are_judged_as_dates():
    """As numbers, each new month was a drift and lay outside of the known range."""
    old, now = (START + pd.to_timedelta(np.arange(600) // 5 + k, unit="D") for k in (0, 120))
    sides = [
        vm.Dataset(pd.DataFrame({"key": keys(d), "until": keys(d + pd.Timedelta("40D"))}))
        for d in (now, old)
    ]
    rep = (vm.drift_suite() + vm.integrity_suite()).without("DuplicateRows").run(*sides)
    assert {r.key for r in rep.results if r.status in ("warn", "fail")} <= {"DuplicateColumns"}
    table = sides[0].df.copy()
    table.loc[:9, "until"], table.loc[10:19, "until"], table.loc[20:21, "key"] = (
        99991231,
        0,
        20990101,
    )
    rep = vm.integrity_suite().run(vm.Dataset(table))
    gaps = rep["HiddenMissing"].blocks[0]["rows"]
    assert gaps == [["until", 20 / 600, "99991231 (10), 0 (10)"]]
    assert rep["FutureDates"].metrics["odd_future_dates"] == 2  # 9999-12-31 is no date to come
    assert rep["BrokenRules"].metrics["broken_rules"] == 1
    line = next(r for r in rep["ColumnProfile"].blocks[0]["rows"] if r[0] == "key")
    assert line[1] == "date" and line[-1] == "2099-01-01" and not np.isfinite(line[4] or np.nan)

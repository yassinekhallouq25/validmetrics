"""Dates of any kind."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import FORMS, days, ds, frame
from validmetrics.calc.dates import length_of_time, on_one_clock, seconds, timestamps


@pytest.mark.parametrize("form", ["%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M", "%m/%d/%Y", "%d %B %Y"])
def test_dates_can_be_strings(form):
    when = pd.Series(pd.date_range("2026-01-20", periods=900, freq="2h"))
    df = frame(900).assign(when=when.dt.strftime(form))
    df["p"] = df["y"]
    df.loc[3, "when"] = "0000-00-00"  # raw data holds junk
    seen = timestamps(df["when"])
    assert seen.isna().tolist() == (np.arange(900) == 3).tolist()
    assert (seen.dt.normalize() == when.dt.tz_localize("UTC").dt.normalize()).sum() == 899
    res = vm.QualityOverTime().run(ds(df, datetime="when", prediction="p"))
    assert res.status == "pass" and res.blocks[0]["x_labels"][0].startswith("20 Jan")


def test_dates_can_be_numbers():
    for value, day in ((2026, "2026-01-01"), (20260305, "2026-03-05"), (1772668800, "2026-03-05")):
        assert timestamps(pd.Series([value, None]))[0] == pd.Timestamp(day, tz="UTC")
    asked = vm.QualityOverTime().run(ds(frame().assign(p="yes", at="2026-03-05"), prediction="p"))
    assert asked.summary == 'Needs a datetime column, such as datetime="at"'


def test_dates_of_any_time_zone_compare():
    """Without a zone, a date counts as UTC. All of these are the same moment."""
    noon = pd.Series(pd.to_datetime(["2026-07-01 12:00", None]))
    paris = noon.dt.tz_localize("UTC").dt.tz_convert("Europe/Paris")
    written = pd.Series(["2026-07-01T07:00:00-05:00", None])
    seen = on_one_clock({"a": paris, "b": noon, "c": written, "d": paris.astype(object)})
    assert {str(when.dt.tz) for when in seen.values()} == {"Europe/Paris"}
    for when in seen.values():
        assert when[0] == pd.Timestamp("2026-07-01 12:00", tz="UTC") and pd.isna(when[1])
        assert when[0].hour == 14  # as the first of them writes it
    ticks = [seconds(s) for s in (paris, noon, written)]
    assert len({t[0] for t in ticks}) == 1 and all(np.isnan(t[1]) for t in ticks)


def test_strings_that_are_dates():
    for form in FORMS[1:]:
        assert ds(pd.DataFrame({"when": days(50, form=form)}), label=None).kind("when") == "date"
    for values in (["10.0.0.1", "192.168.1.1"], ["1.2.3", "2.0.1"], ["12/50", "3/4"], ["", "-"]):
        assert vm.Dataset(pd.DataFrame({"v": values})).kind("v") == "cat", values
    old, new = (
        frame(seed=k).assign(when=days(1200, start, form="%Y-%m-%d"))
        for k, start in ((1, "2024-01-01"), (2, "2025-06-01"))
    )
    rep = vm.drift_suite().run(ds(new), ds(old))  # later dates are no new categories
    assert rep.counts["fail"] == rep.counts["warn"] == 0, rep
    as_dates = old.assign(when=pd.to_datetime(old["when"]))
    res = vm.SchemaMatch().run(ds(new), ds(as_dates))
    assert res.blocks[0]["rows"] == [["when", "type changed", "date to date as text"]]


def test_a_length_of_time_has_a_unit():
    week = pd.Timedelta(7, "D")
    for given in (
        "7D",
        "7 days",
        "168h",
        "168:00:00",
        week,
        week.to_pytimedelta(),
        week.to_numpy(),
    ):
        assert length_of_time(given) == week, given
    for wrong in ("7", " 7.0", 7, 7.0, np.int64(7), "", "-7D", "0D", "weekly", None):
        with pytest.raises(ValueError, match='such as "7D"'):
            length_of_time(wrong)

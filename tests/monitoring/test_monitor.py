"""Batch after batch."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

import validmetrics as vm
from samples import frame01, weekly
from validmetrics.integrations import messages
from validmetrics.monitoring.monitor import AlertRaised
from validmetrics.report import locks


@pytest.fixture
def monitor(tmp_path, model):
    train = vm.Dataset(weekly(0, 3000), "y", datetime="when", name="Train")
    return vm.Monitor(train, model=model, history=tmp_path / "runs", every="7D")


def names(result):
    return [a.key for a in result.alerts]


def after(monitor, weeks=4):
    """A monitor that has seen a few normal weeks."""
    for w in range(1, weeks + 1):
        assert monitor.check(weekly(w)).alerts == []
    return monitor


def test_a_normal_week_is_no_news(monitor):
    result = after(monitor).check(weekly(5), about={"Model version": "churn 3"})
    assert not result.is_news and result.raise_if_alert() is result
    assert result.message() == "Monitoring: no alerts\nModel version: churn 3"
    assert result.report["BatchSize"].metrics["usual_rows"] == 600
    assert result.report["BatchDates"].metrics["since_last"] == pytest.approx(1, abs=0.1)
    assert "drifted_importance" in result.report["FeatureDrift"].metrics
    assert ["Model version", "churn 3"] in result.report._payload()["facts"]
    assert monitor.history.runs()[-1]["meta"]["about"] == {"Model version": "churn 3"}


@pytest.mark.parametrize(
    "broken, key",
    [
        (lambda df: df.iloc[:0], "BatchSize"),
        (lambda df: df.head(40), "BatchSize"),
        (lambda df: df.drop(columns="b"), "SchemaMatch"),
        (lambda df: df.assign(b=df["b"].where(df.index % 2 == 0)), "NewMissingValues"),
        (lambda df: df.assign(b=df["b"] * 100), "OutOfRange"),
        (lambda df: df.assign(c=df["c"].str.upper()), "NewCategories"),
    ],
)
def test_a_broken_batch_is_an_alert_at_once(monitor, broken, key):
    result = after(monitor).check(broken(weekly(5)), at="2026-02-16")
    assert key in names(result) and result.is_news
    with pytest.raises(AlertRaised, match=result.alerts[0].name):
        result.raise_if_alert()


def test_drift_waits_for_a_second_time(monitor):
    after(monitor)
    first = monitor.check(weekly(5, shift=1))
    assert first.report["FeatureDrift"].status == "fail" and first.alerts == []
    second = monitor.check(weekly(6, shift=1))
    assert "FeatureDrift" in names(second) and second.is_news
    assert "of what the model relies on" in second.message("https://example.com/r")
    third = monitor.check(weekly(7, shift=1))
    assert "Still: Feature drift (3 failures since" in third.message()
    fourth = monitor.check(weekly(8))
    assert fourth.alerts == [] and not fourth.is_news
    fifth = monitor.check(weekly(9))
    assert "Feature drift" in fifth.cleared and "Fine again: " in fifth.message()


def test_a_job_that_runs_twice_counts_once(monitor):
    after(monitor)
    for _ in range(3):
        assert monitor.check(weekly(5, shift=1)).alerts == []
    assert len(monitor.history) == 7
    # And an older week does not know about later ones.
    assert monitor.check(weekly(3)).report["BatchDates"].metrics["since_last"] > 0


def test_a_broken_batch_does_not_become_usual(monitor):
    after(monitor)
    for w in range(5, 9):
        assert "BatchSize" in names(monitor.check(weekly(w, 60)))


def test_the_same_file_again(monitor):
    after(monitor)
    result = monitor.check(weekly(4), at="2026-02-15")
    assert names(result) == ["BatchDates"] and "nothing here is new" in result.message()


def test_labels_can_come_later_and_new_columns_do_not_disturb_the_model(monitor):
    result = after(monitor).check(weekly(5, extra=1).drop(columns="y"))
    assert result.alerts == [] and result.report["ClassificationQuality"].status == "skip"
    assert result.report["PredictionDrift"].status == "pass"


def test_stored_predictions_need_no_model(tmp_path, model):
    train = vm.Dataset(weekly(0, 3000), "y", datetime="when")
    path = vm.Reference(train, model, threshold=0.4).save(tmp_path / "ref.json.gz")
    df = weekly(1)
    p = model.predict_proba(df)[:, 1]
    result = vm.Monitor(path, history=tmp_path / "runs").check(df.assign(proba=p))
    quality = result.report["ClassificationQuality"]
    assert quality.status == "pass" and quality.metrics["reference_f1"] is not None
    assert result.report.meta["threshold"] == 0.4


def test_overdue(monitor):
    assert monitor.overdue() == "No batch has come yet."
    after(monitor, 1)
    assert monitor.overdue("2026-01-25") == ""
    assert "The next one was due on 25 Jan 2026" in monitor.overdue("2026-01-31")
    monitor.every = None
    with pytest.raises(ValueError, match="how often"):
        monitor.overdue()


@pytest.mark.parametrize("ahead", [timedelta(days=14), timedelta(days=73 * 365)])
def test_a_batch_with_a_date_that_can_not_be_yet_did_come(tmp_path, ahead):
    """It predicts a time to come, or somebody made a slip."""
    suite = vm.Suite("Daily", [vm.BatchSize()])
    monitor = vm.Monitor(frame01(200), history=tmp_path, suite=suite, every="1D")
    report = suite.run(frame01(200))
    for day in (1, 2, 3):
        report.created = datetime(2026, 1, day, 10, tzinfo=timezone.utc)
        monitor.history.add(report, at=report.created + ahead)
    assert monitor.overdue("2025-12-30") == "No batch has come yet."
    assert monitor.overdue("2026-01-04") == ""
    late = "The last batch came on 03 Jan 2026. The next one was due on 04 Jan 2026."
    assert monitor.overdue("2026-01-06") == monitor.overdue("2026-01-19") == late


@pytest.mark.parametrize("zone", ["Europe/Paris", "America/New_York", None])
def test_a_day_is_that_of_the_batch(tmp_path, zone):
    """At midnight in Paris, it is still the day before in UTC."""
    suite = vm.Suite("Daily", [vm.DuplicateRows()])

    def day(text):
        when = pd.Timestamp(text, tz=zone)
        return vm.Dataset(pd.concat([frame01(200)] * 2).assign(when=when), "y", datetime="when")

    watched = vm.Monitor(day("2026-03-01"), history=tmp_path, suite=suite, every="1D", after=1)
    watched.check(day("2026-04-07"))
    message = watched.check(day("2026-04-08")).message()
    assert "2 failures since 07 Apr 2026" in message
    facts = dict(watched.history._payload("Daily")["facts"])
    assert (facts["First"], facts["Latest"]) == ("07 Apr 2026", "08 Apr 2026")
    late = watched.overdue(now="2026-04-20")
    assert late == "The last batch is for 08 Apr 2026. The next one was due on 09 Apr 2026."
    at = watched.history.to_frame()["at"]
    assert at.max() == pd.Timestamp("2026-04-08", tz=zone or "UTC")


def test_a_date_in_the_future_is_a_slip(monitor):
    df = weekly(1)
    df.loc[0, "when"] = pd.Timestamp("2204-01-01")
    monitor.check(df)
    assert monitor.history.runs()[0]["at"].startswith("2026-01")


@pytest.mark.parametrize("live", [True, False])
def test_a_row_from_the_evening_in_a_batch_that_comes_every_hour(tmp_path, live):
    """The batches after it are neither old nor late.

    live: whether they are checked now, or long after with the date that each of them is for
    """
    suite = vm.Suite("Hourly", [vm.BatchDates()])
    start = pd.Timestamp("2026-01-05 08:00", tz="Europe/Paris")
    if live:
        start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=5)

    def check(hour, *more):
        when = [start + pd.Timedelta(hours=h) for h in (hour - 0.5, hour, *more)]
        batch = vm.Dataset(pd.DataFrame({"when": when, "x": 0.0}), datetime="when")
        return monitor.check(batch, at=None if live else when[1])

    monitor = vm.Monitor(frame01(9), history=tmp_path, suite=suite, every="1h", after=1)
    check(1)
    found = [check(2), check(3, 13), check(4), check(5)]
    assert not any(result.alerts or result.late for result in found)
    results = [result.report["BatchDates"] for result in found]
    assert [res.status for res in results] == ["pass", "warn", "pass", "pass"]
    assert "Left out: 1 row with a date in the future." in results[1].summary


@pytest.mark.parametrize("ahead", [timedelta(minutes=30), timedelta(hours=9), -timedelta(hours=2)])
def test_a_missing_hour_is_noticed_on_any_clock(tmp_path, ahead):
    """The dates come without a time zone, from a place where it is nine hours later."""
    suite = vm.Suite("Hourly", [vm.BatchSize()])
    monitor = vm.Monitor(frame01(200), history=tmp_path, suite=suite, every="1h")
    report = suite.run(frame01(200))
    for hour in (7, 8, 9):
        report.created = datetime(2026, 1, 1, hour, tzinfo=timezone.utc)
        monitor.history.add(report, at=report.created + ahead)
    assert (monitor.overdue("2026-01-01 09:20") == "") == (ahead > timedelta(0))
    assert "The next one was due on 01 Jan 2026" in monitor.overdue("2026-01-01 11:31")


def test_one_wrong_date_does_not_make_all_other_batches_late(tmp_path):
    data, suite = frame01(200), vm.Suite("Volume", [vm.BatchSize()])
    monitor = vm.Monitor(data, history=tmp_path, suite=suite, every="7D")
    monitor.check(data, at="2262-01-01")
    broken = monitor.check(data.iloc[:0], at="2026-01-01")
    assert not broken.late and broken.is_news and broken.unresolved
    assert "last batch is for 01 Jan 2026" in monitor.overdue("2026-02-01")
    # Whoever predicts a time to come has only such dates, and there the order counts.
    assert monitor.check(data, at="2261-01-01").late


def test_monitor_takes_your_suite_and_leaves_it_as_it_was(tmp_path):
    suite = vm.Suite("Mine", [vm.FeatureDrift(), vm.BatchSize()])
    suite["BatchSize"].expect("rows", vm.gte(1000))
    monitor = vm.Monitor(weekly(0), history=tmp_path, suite=suite, after=1)
    assert names(monitor.check(weekly(1))) == ["BatchSize"]
    assert suite["BatchSize"].earlier == [] and suite["FeatureDrift"].importance == {}
    assert (tmp_path / "t.html").samefile(monitor.save_html(tmp_path / "t.html"))


@pytest.mark.parametrize(
    "bad",
    [
        *(dict(every=wrong) for wrong in ("weekly", "-1D", "7", " 7.0", 7)),
        dict(after=0),
        dict(escalate=0),
    ],
)
def test_settings_that_make_no_sense(tmp_path, bad):
    with pytest.raises(ValueError):
        vm.Monitor(weekly(0), history=tmp_path, **bad)


def test_an_empty_batch_is_an_alert_for_any_suite(tmp_path, monkeypatch):
    """No check but BatchSize has something to say about it, and not every suite has that one."""
    data, said, where = pd.DataFrame({"x": range(200)}), [], "https://example.com/hook"
    mine = vm.Suite("Mine", [vm.SchemaMatch()])
    monkeypatch.setattr(messages, "_post", lambda result, *_: said.append(result.message()) or True)

    def check(day, batch, suite=mine):
        monitor = vm.Monitor(data, history=tmp_path, suite=suite)
        result = monitor.check(batch, at=f"2026-01-{day:02}")
        messages.to_slack(result, where)
        return result

    empty = data.iloc[:0]
    assert not check(1, data).alerts and not said
    first = check(2, empty)
    assert names(first) == ["BatchSize"] and first.is_news and len(said) == 1
    with pytest.raises(AlertRaised, match="The batch is empty"):
        first.raise_if_alert()
    again = check(3, empty)
    assert names(again) == ["BatchSize"] and not again.is_news and len(said) == 1
    fine = check(4, data)
    assert not fine.alerts and not fine.unresolved and fine.cleared == ["Batch size"]
    assert said[1:] == ["Mine: no alerts\nFine again: Batch size"]
    assert [r.id for r in fine.report.results] == ["SchemaMatch"]  # your report stays yours

    check(5, empty)
    assert not check(5, data).unresolved and "Fine again" in said[-1]  # the job ran again
    check(7, data)
    late = check(6, empty)  # which was over before it came
    assert late.late and names(late) == ["BatchSize"] and not late.unresolved and len(said) == 4

    # An alert of a check that was taken out is dropped, and an empty batch still is one.
    assert names(check(8, data.rename(columns={"x": "z"}))) == ["SchemaMatch"]
    other = check(9, empty, vm.Suite("Mine", [vm.MissingValues()]))
    assert [*other.unresolved] == ["BatchSize"]
    # Whoever expects empty batches can say so, with the code in the report.
    code = {"suite": mine, "vm": vm}
    exec(other.report["BatchSize"].accept, code)
    assert not check(10, empty, code["suite"]).unresolved.keys() & {"BatchSize"}


def test_an_alert_waits_for_its_recovery(tmp_path):
    data = frame01(200)
    suite = vm.Suite("Gaps", [vm.MissingValues()])
    monitor = vm.Monitor(data, suite=suite, history=tmp_path)
    broken = data.assign(a=float("nan"))
    monitor.check(broken, at="2025-01-01")
    assert monitor.check(broken, at="2025-01-02").alerts
    recovering = monitor.check(data, at="2025-01-03")
    assert recovering.pending and not recovering.alerts
    with pytest.raises(AlertRaised):
        recovering.raise_if_alert(include_pending=True)
    assert monitor.check(data, at="2025-01-04").cleared


@pytest.mark.parametrize("names", [["Gaps (2)"], ["Gaps", "Gaps"]])
def test_a_check_with_a_number_behind_its_name(tmp_path, names):
    """The report calls the second of two "Gaps (2)". One check alone can have that name as well."""
    data = frame01(200)
    suite = vm.Suite("Mine", [vm.MissingValues().named(name) for name in names])
    monitor = vm.Monitor(data, suite=suite, history=tmp_path, after=1)
    found = monitor.check(data.assign(a=float("nan")))
    assert len(found.alerts) == len(names) and "Gaps (2)" in found.unresolved


def test_a_history_that_cannot_be_read(tmp_path):
    data = frame01(200)
    monitor = vm.Monitor(data, suite=vm.Suite("Gaps", [vm.MissingValues()]), history=tmp_path)
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(ValueError, match="bad.json"):
        monitor.check(data)


def test_two_runs_at_once(tmp_path, monkeypatch):
    data = frame01(200)
    monitor = vm.Monitor(data, suite=vm.Suite("Gaps", [vm.MissingValues()]), history=tmp_path)
    monkeypatch.setattr(locks, "WAIT", 0)
    with monitor.history.exclusive(), pytest.raises(RuntimeError, match="busy"):
        monitor.check(data)
    assert len(monitor.history) == 0 and monitor.check(data).report.passed


def test_an_error_of_its_own_is_not_hidden_by_a_broken_batch(tmp_path):
    """A model can fail because of a new category. A bug in your cost function has another cause."""
    data = frame01(600).assign(said=1)
    new = data.assign(c=data["c"].where(data.index % 9 > 0, "unseen"))

    def check(model=None, **settings):
        role = {"prediction": "said"} if model is None else {}
        train = vm.Dataset(data, "y", features=["a", "b", "c"], **role)
        fair = vm.GroupFairness("c", **settings)
        suite = vm.Suite("Mine", [vm.NewCategories(), vm.ClassificationQuality(), fair])
        where = tmp_path / str(len(list(tmp_path.glob("*"))))
        monitor = vm.Monitor(train, model=model, history=where, suite=suite)
        Encoder.is_up = model is not offline
        return monitor.check(new)

    class Encoder:
        is_up = True

        def predict(self, X):
            if not self.is_up:
                raise ConnectionError("the server is down")
            return X["c"].map({"x": 0, "y": 1, "z": 1}).astype(int)  # no whole number for a gap

    offline = Encoder()
    result = check(Encoder())
    assert result.report["GroupFairness.c"].lacks == "answers" and names(result) == [
        "NewCategories"
    ]

    def buggy(true, predicted, rows):
        raise RuntimeError("no price today")

    result = check(cost=buggy)
    assert names(result) == ["GroupFairness.c", "NewCategories"]
    assert "no price today" in result.message()
    assert "ClassificationQuality" in names(check(offline))


def test_automatic_size_does_not_clear_a_real_schema_alert(tmp_path):
    data = pd.DataFrame({"x": range(5)})
    suite = vm.Suite("Mine", [vm.SchemaMatch().named("BatchSize")])
    monitor = vm.Monitor(data, history=tmp_path, suite=suite)
    bad = data.rename(columns={"x": "z"})
    first = monitor.check(bad, at="2026-01-01")
    assert names(first) == ["BatchSize"] and not first.cleared
    empty = monitor.check(data.iloc[:0], at="2026-01-02")
    assert set(empty.unresolved) == {"BatchSize", "BatchSize (2)"}
    again = monitor.check(bad, at="2026-01-03")
    assert names(again) == ["BatchSize"] and again.cleared == ["Batch size"]
    assert again.alerts[0].runs == 2
    assert not monitor.check(data, at="2026-01-04").unresolved


@pytest.mark.parametrize("zone,ahead", [("UTC", 2), (None, 12), ("UTC", 1)])
def test_clock_grace_cannot_advance_the_next_batch(tmp_path, zone, ahead):
    start = pd.Timestamp("2026-01-01", tz=zone)

    def batch(*hours):
        times = [start + pd.Timedelta(hours=h) for h in hours]
        return vm.Dataset(pd.DataFrame({"t": times}), datetime="t")

    suite = vm.Suite("Dates", [vm.BatchDates()])
    monitor = vm.Monitor(batch(0), history=tmp_path, every="1h", suite=suite)
    first = monitor.check(batch(0, ahead), at=start)
    second = monitor.check(batch(1), at=start + pd.Timedelta(hours=1))
    assert first.report.status == second.report.status == "pass"
    assert second.report["BatchDates"].metrics["since_last"] == 1
    assert not second.alerts


@pytest.mark.parametrize("explicit", [True, False])
def test_size_keeps_its_key_when_another_check_is_absent(tmp_path, explicit):
    data = pd.DataFrame({"x": range(200)})
    checks = [vm.RegressionQuality().named("BatchSize")]
    if explicit:
        checks.append(vm.BatchSize())
    monitor = vm.Monitor(data, history=tmp_path, suite=vm.Suite("Mine", checks))
    empty = monitor.check(data.iloc[:0], at="2026-01-01")
    assert names(empty) == ["BatchSize (2)"]
    full = monitor.check(data, at="2026-01-02")
    assert not full.unresolved and full.cleared == ["Batch size"]
    assert not monitor.check(data, at="2026-01-03").unresolved


def test_an_old_file_does_not_make_the_next_one_look_new(tmp_path):
    """The same batch comes again, right after one that is older still."""
    monitor = vm.Monitor(vm.Dataset(weekly(0, 3000), "y", datetime="when"), history=tmp_path)
    for week, day, stale in ((3, 1, False), (1, 2, True), (3, 3, True), (4, 4, False)):
        result = monitor.check(weekly(week), at=f"2026-03-{day:02d}")
        assert ("BatchDates" in names(result)) == stale, day


def test_a_batch_with_the_month_first(tmp_path):
    """What the reference tells about the dates also holds for the date of a batch."""
    form = "%m/%d/%Y"
    train = weekly(1, 3000).assign(when=lambda t: t["when"].dt.strftime(form))
    monitor = vm.Monitor(vm.Dataset(train, "y", datetime="when"), history=tmp_path, every="7D")
    for start, newest in (("2026-04-01", "05 Apr 2026"), ("2026-04-06", "10 Apr 2026")):
        when = pd.Series(pd.date_range(start, periods=600, freq="12min")).dt.strftime(form)
        result = monitor.check(weekly(2).assign(when=when))
        assert pd.Timestamp(result.report.meta["newest"]).strftime("%d %b %Y") == newest
    assert newest in result.report["BatchDates"].summary

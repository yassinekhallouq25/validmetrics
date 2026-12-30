"""Many runs: how they are kept, and what the trends say."""

import json
from datetime import datetime, timezone

import pandas as pd
import pytest

import validmetrics as vm
from samples import REPO, ds, frame01, told
from validmetrics.report.export import SCHEMA, as_run


def test_history(tmp_path):
    hist = vm.History(tmp_path / "runs")
    ref = vm.Dataset(frame01(seed=9), "y", name="Old")
    for day, shift in ((3, 1.0), (1, 0.0), (2, 0.5)):
        rep = vm.drift_suite().run(vm.Dataset(frame01(seed=day, shift=shift), "y"), ref)
        hist.add(rep, at=datetime(2026, 1, day, tzinfo=timezone.utc))
    assert len(hist) == 3
    runs = hist.to_frame()
    first, second, third = runs[runs["metric"] == "domain_auc"]["value"]
    assert first < second < third
    assert hist._payload(None)["names"] == ["Current", "Old"]  # the same reference in every run
    pages = {c["id"]: c for c in hist._payload(None)["checks"]}
    assert pages["FeatureDrift"]["figures"][0][1] == "of features drifted"
    assert len(pages["FeatureDrift"]["blocks"][0]["statuses"]) == 3
    drawn = {b["title"] for b in pages["FeatureDrift"]["blocks"]}
    assert "Drifted features" in drawn and "Coverage" not in drawn  # nothing was left out
    assert (tmp_path / "t.html").samefile(hist.save_html(tmp_path / "t.html"))


def gate(name, value):
    """A check that warns from 1 on and fails from 2 on."""

    def find(ctx):
        return {"v": value}

    find.__name__ = name
    made = vm.check(name.capitalize())(find)()
    return made.expect("v", vm.lt(1), severity="warn").expect("v", vm.lt(2))


def test_trends_say_what_changed(tmp_path):
    runs = [
        dict(quality=0, drift=1, size=2, gaps=1),
        dict(quality=2, drift=0, size=1, gaps=1, fresh=2),
        dict(quality=2, drift=0, size=1, gaps=1, fresh=2),
    ]
    hist, said = vm.History(tmp_path), []
    for day, values in enumerate(runs, 1):
        report = vm.Suite("Weekly", [gate(k, v) for k, v in values.items()]).run(frame01())
        hist.add(report, at=datetime(2026, 1, day, tzinfo=timezone.utc))
        page = hist._payload(None)
        said.append([told(page["story"]), {c["id"] for c in page["checks"] if c["tag"]}])
    assert said[0] == ["", set()]
    assert said[1][0] == (
        "Since 01 Jan, Quality now fails. Drift is fine again and Size no longer fails, but needs "
        "a look."
    )
    assert said[1][1] == {"quality"}
    assert said[2] == ["Nothing changed since 02 Jan.", set()]


def test_a_check_that_was_not_in_the_latest_run_has_no_result(tmp_path):
    """It was taken out of the suite, or the last batch was empty. What it said before is old."""
    hist = vm.History(tmp_path)
    for day, values in ((1, dict(size=0, gaps=2)), (2, dict(size=0, gaps=2)), (3, dict(size=1))):
        report = vm.Suite("Daily", [gate(k, v) for k, v in values.items()]).run(frame01(50))
        hist.add(report, at=datetime(2026, 1, day, tzinfo=timezone.utc))
        size, gaps = hist._payload("Daily")["checks"]
        assert size["status"] == report["size"].status and size["gauges"]
        assert (gaps["status"] == "fail") == (day < 3)
    assert gaps["status"] == "skip" and not (gaps["gauges"] or gaps["metrics"] or gaps["tag"])
    assert gaps["summary"].startswith("Not in the latest run. On 02 Jan: ")
    runs, chart = gaps["blocks"]
    assert runs["statuses"] == ["fail", "fail", None]
    assert chart["series"][0]["points"] == [[0, 2], [1, 2]] and len(chart["x_labels"]) == 3
    assert chart["bands"]  # what it was judged by then


def test_a_second_run_for_a_date_takes_the_place_of_the_first(tmp_path):
    hist, day = vm.History(tmp_path), pd.Timestamp("2026-06-01", tz="UTC")
    gaps = frame01().assign(a=None)
    bad, good = (vm.Suite("Daily", [vm.MissingValues()]).run(d) for d in (gaps, frame01()))
    for report, at in ((good, day), (bad, day + pd.Timedelta(1, "D")), (good, day)):
        hist.add(report, at=at)
    hist.add(good, at=day + pd.Timedelta(1, "D"))
    assert len(hist.runs()) == len(hist) == 4  # nothing is thrown away
    page = hist._payload("Daily")
    assert page["facts"][0] == ["Runs", "2"] and page["checks"][0]["status"] == "pass"
    assert page["checks"][0]["blocks"][0]["statuses"] == ["pass", "pass"]
    assert hist.to_frame()["at"].nunique() == 2 and not hist.to_frame().duplicated().any()
    hist.add(bad, at=day, tags={"region": "north"})
    assert hist._payload("Daily")["facts"][0] == ["Runs", "3"]


def test_runs_of_one_date_are_told_apart(tmp_path):
    hist = vm.History(tmp_path)

    def add(value, at, **tags):
        report = vm.Suite("Daily", [gate("size", value)]).run(frame01(50))
        hist.add(report, at=pd.Timestamp(at, tz="UTC"), tags=tags)
        page = hist._payload("Daily")
        return page["checks"][0]["blocks"][0]["labels"], told(page["story"])

    add(0, "2025-01-01", model="A", region="EU")
    both = ["01 Jan (model=A, region=EU)", "01 Jan (model=B)"]
    assert add(0, "2025-01-01", model="B")[0] == both
    ticks, story = add(2, "2025-01-01", model="B")  # which takes the place of the one before
    assert ticks == both and story == "Since 01 Jan (model=A, region=EU), Size now fails."
    table = hist.to_frame()
    assert [*zip(table["tags"], table["value"])] == [("model=A, region=EU", 0), ("model=B", 2)]
    assert not table.drop(columns="value").duplicated().any()
    assert add(0, "2025-06-01")[0] == [*both, "01 Jun"] and hist.to_frame()["tags"].iloc[-1] == ""
    named = ["01 Jan 2025 (model=A, region=EU)", "01 Jan 2025 (model=B)", "01 Jun 2025"]
    assert add(0, "2026-01-01")[0] == [*named, "01 Jan 2026"]
    assert add(0, "2026-01-01 08:00")[0][-2:] == ["01 Jan 2026 00:00", "01 Jan 2026 08:00"]


def test_a_broken_run_does_not_hide_the_others(tmp_path):
    hist = vm.History(tmp_path)
    for day in (1, 2):
        rep = vm.Suite("Weekly", [gate("size", day)]).run(frame01())
        good = hist.add(rep, at=datetime(2026, 1, day, tzinfo=timezone.utc))
    run = json.loads(good.read_text(encoding="utf-8"))
    check = run["checks"][0]
    broken = {
        "cut off": '{"name": "Weekly", "at": ',
        "something else": "[1, 2]",
        "no date": {**run, "at": "yesterday"},
        "made at no time": {**run, "created": "bad"},
        "odd meta": {**run, "meta": [1]},
        "odd tags": {**run, "tags": "north"},
        "no name": {k: v for k, v in run.items() if k != "name"},
        "no numbers": {**run, "checks": [{k: v for k, v in check.items() if k != "metrics"}]},
        "odd status": {**run, "checks": [{**check, "status": "fine"}]},
        "odd limits": {**run, "checks": [{**check, "conditions": [{"metric": "v"}]}]},
        "of a later version": {**run, "schema_version": SCHEMA + 1, "version": "9.9"},
    }
    for name, text in broken.items():
        text = text if isinstance(text, str) else json.dumps(text)
        (tmp_path / f"{name}.json").write_text(text, encoding="utf-8")
    with pytest.warns(UserWarning, match="Left out .*, which can't be read") as told:
        assert len(hist.runs()) == 2
    assert all(any(name in str(w.message) for w in told) for name in broken)
    assert any("written by validmetrics 9.9, which is newer" in str(w.message) for w in told)
    with pytest.warns(UserWarning):
        assert "Weekly over time" in hist.to_html() and len(hist.to_frame()) == 2


def test_the_same_check_twice_has_two_trends(tmp_path):
    cur, ref = (ds(frame01(300, seed=s)) for s in (1, 2))
    a, b = (vm.StatisticsChange().only(c) for c in ("a", "b"))
    hist = vm.History(tmp_path)
    for day, checks in ((1, [a, b, gate("size", 0)]), (2, [a, b, gate("size", 2)])):
        hist.add(vm.Suite("Two", checks).run(cur, ref), at=datetime(2026, 1, day))
    pages = hist._payload(None)["checks"]
    assert [c["id"] for c in pages] == ["StatisticsChange", "StatisticsChange (2)", "size"]
    assert [c["name"] for c in pages][:2] == ["Change in averages", "Change in averages (2)"]
    names = vm.History(tmp_path / "named")  # those of your own hold in any order
    for day, checks in ((1, [a.named("A"), b.named("B")]), (2, [b, a])):
        names.add(vm.Suite("Two", checks).run(cur, ref), at=datetime(2026, 1, day))
    runs = names.to_frame()
    for name, column in (("A", "a"), ("B", "b")):
        metrics = runs[runs["check"] == name]["metric"]
        assert {m.split(".")[1] for m in metrics if "." in m} == {column}


@pytest.mark.parametrize("version", ["0.9.0", "0.10.1"])
def test_runs_of_older_versions_stay_readable(tmp_path, version):
    """The folder ``runs`` has a real one of each version that stored something else than this."""
    name = f"{version}.json"
    (tmp_path / name).write_text((REPO / "tests" / "runs" / name).read_text(encoding="utf-8"))
    hist = vm.History(tmp_path)
    cur, ref = (ds(frame01(400, seed=s).assign(p=1), prediction="p") for s in (1, 2))
    report = vm.Suite("Weekly", [vm.FeatureDrift(), vm.ClassificationQuality()]).run(cur, ref)
    hist.add(report)
    old, new = hist.runs()
    assert old.get("version") == (None if version == "0.9.0" else version)
    assert (new["schema_version"], new["version"]) == (SCHEMA, vm.__version__)
    page = hist._payload(None)
    assert "Feature drift is fine again" in told(page["story"])
    assert all(len(c["blocks"][0]["statuses"]) == 2 for c in page["checks"])
    assert len({c["id"] for c in page["checks"]}) == len(page["checks"])
    assert set(hist.to_frame()["at"]) and "Weekly over time" in hist.to_html()


def test_exports_have_a_version_and_all_that_a_page_needs(tmp_path):
    """Files for other programs hold the same as those in a history."""
    rep = vm.drift_suite().run(ds(frame01(300, seed=1)), ds(frame01(300, seed=2)))
    path = tmp_path / "report.json"
    rep.to_json(path)
    run = json.loads(path.read_text(encoding="utf-8"))
    assert list(run)[:3] == ["schema_version", "version", "name"]
    for check, result in zip(run["checks"], rep.results):
        assert (check["key"], check["weight"]) == (result.key, result.weight)
        assert set(check["labels"]) == set(check["metrics"])


def test_monitor_cache_refreshes_replaced_and_removed_files(tmp_path, monkeypatch):
    hist = vm.History(tmp_path)
    report = vm.Suite("Daily", [vm.MissingValues()]).run(frame01())
    path = hist.add(report)
    assert hist.monitoring_runs("Daily")[0]["checks"][0]["status"] == "pass"
    with monkeypatch.context() as patch:

        def unexpected(*args, **kwargs):
            raise AssertionError("Re-read unchanged history")

        patch.setattr(type(path), "read_text", unexpected)
        assert hist.monitoring_runs("Daily")
    path.write_text("{", encoding="utf8")
    with pytest.raises(ValueError, match="Unreadable history"):
        hist.monitoring_runs("Daily")
    path.unlink()
    assert not hist.monitoring_runs("Daily")


def test_trends_have_no_chart_of_rows_that_nobody_judges(tmp_path):
    check = vm.ClassificationQuality().expect("prediction_coverage", vm.gte(0.9))
    suite = vm.Suite("Daily", [check, vm.GroupFairness("c"), vm.MissingPredictions()])
    data, hist = frame01().assign(p=lambda d: d["y"].map(str)), vm.History(tmp_path)

    def charts(day, batch):
        hist.add(suite.run(ds(batch, prediction="p")), at=datetime(2026, 1, day))
        return [[b["title"] for b in c["blocks"]] for c in hist._payload("Daily")["checks"]]

    charts(1, data)
    quality, fair, missing = charts(2, data)
    assert "Share of labelled rows with a prediction" in quality
    assert not [title for title in fair if "ows" in title]
    odd = "Rows with a prediction that looks like a gap"  # which there never was
    assert odd not in missing
    assert odd in charts(3, data.assign(p=data["p"].where(data.index > 9, "nan")))[2]
    amounts = ds(data.assign(y=data["a"], p=data["b"]), prediction="p", task="regression")
    for day in (1, 2):
        run = vm.Suite("Amounts", [vm.RegressionQuality()]).run(amounts)
        hist.add(run, at=datetime(2026, 1, day))
    (page,) = hist._payload("Amounts")["checks"]
    titles = {b["title"] for b in page["blocks"]}
    assert "Mean absolute percentage error" in titles and not [t for t in titles if "MAPE" in t]


@pytest.mark.parametrize(
    "said, lacks",
    [
        ("ValueError: predict failed on a DataFrame with a and b: KeyError: 'c'", "answers"),
        ("ValueError: predict_proba failed on a DataFrame with a: ValueError: no", "answers"),
        ("ValueError: Column not found: 'region'", "column"),
        ("ValueError: the current data has no column 'region'", "column"),
        ("RuntimeError: no price today", ""),
    ],
)
def test_errors_of_older_versions_tell_what_they_lacked(said, lacks):
    run = vm.Suite("Daily", [vm.MissingValues()]).run(frame01(100)).to_dict()
    run["at"], check = "2026-01-01", run["checks"][0]
    del check["lacks"]
    check.update(status="error", summary=said)
    assert as_run(run)["checks"][0]["lacks"] == lacks
    assert (
        as_run({**run, "checks": [{**check, "lacks": "column"}]})["checks"][0]["lacks"] == "column"
    )


def test_the_date_of_a_run_can_be_a_text(tmp_path):
    hist = vm.History(tmp_path)
    for at in ("2026-01-02", "2026-01-01T10:00:00+02:00"):
        hist.add(vm.Suite("One", [vm.MissingValues()]).run(frame01()), at=at)
    assert [r["at"][:16] for r in hist.runs()] == ["2026-01-01T08:00", "2026-01-02T00:00"]  # UTC
    stored = [json.loads(p.read_text(encoding="utf-8"))["at"] for p in tmp_path.glob("*T080000*")]
    assert stored == ["2026-01-01T10:00:00+02:00"]

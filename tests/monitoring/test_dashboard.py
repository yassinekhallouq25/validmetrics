"""The page with all models, and the server that shows it."""

import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import validmetrics as vm
from samples import ds, frame
from validmetrics.cli import main
from validmetrics.monitoring.alerts import Patience, alert_state, alert_states
from validmetrics.monitoring.server import server

START = datetime(2026, 1, 5, tzinfo=timezone.utc)


def model_ab():
    old = frame(1500, 2)
    return LogisticRegression().fit(old[["a", "b"]], old["y"])


def week(k):
    return START + timedelta(weeks=k)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """A model that is fine, and one whose label no longer follows what it learned."""
    folder, model = tmp_path_factory.mktemp("models"), model_ab()
    train = ds(frame(1500, 1), features=["a", "b"])
    for name in ("fine", "broken"):
        monitor = vm.Monitor(vm.Reference(train, model), model, folder / name, every="7D")
        for k in range(5):
            batch = frame(600, 10 + k)[["a", "b", "y"]]
            if name == "broken" and k >= 3:
                batch["y"] = np.random.default_rng(k).permutation(batch["y"])
            monitor.check(batch, at=week(k), about={"Model version": "3"})
    return folder


def test_all_models_at_once(runs):
    state = vm.Dashboard(runs).state(now=week(4) + timedelta(days=1))
    bad, good = state["models"]
    assert [bad["name"], good["name"]] == ["broken", "fine"]  # what needs someone comes first
    assert bad["status"] == "alert" and "open alert" in bad["said"]
    alert = next(a for a in bad["alerts"] if a["name"] == "Prediction quality")
    assert alert["failures"] == 2 and alert["since"] == "26 Jan 2026" and alert["why"]
    assert [b["status"] == "fail" for b in bad["batches"]] == [False] * 3 + [True] * 2
    assert "Prediction quality" in bad["batches"][-1]["new"]
    assert good["status"] == "fine" and good["alerts"] == [] and not good["late"]
    assert ["Model version", "3"] in good["facts"] and ["Expected", "every 7 days"] in good["facts"]
    (score, *_) = bad["charts"]
    assert score["title"] == "F1 (macro)" and len(score["values"]) == len(score["names"]) == 5
    assert score["statuses"][-1] == "fail" and score["limit"]["at"] > score["values"][-1]
    json.dumps(state, allow_nan=False)


def test_it_says_when_a_batch_is_late(runs):
    state = vm.Dashboard(runs / "fine").state(now=week(7))
    (model,) = state["models"]
    assert model["status"] == "late" and "The next one was due on 09 Feb 2026" in model["late"]
    # Without a monitor nobody said how often one comes. You can.
    history = vm.History(runs / "by hand")
    history.add(vm.integrity_suite().run(ds(frame(100, 1))), at=week(0))
    assert not vm.Dashboard(history).state(now=week(9))["models"][0]["late"]
    assert vm.Dashboard(history, every="7D").state(now=week(9))["models"][0]["late"]


def test_one_failure_is_watched(tmp_path):
    model = model_ab()
    monitor = vm.Monitor(ds(frame(1500, 1), features=["a", "b"]), model, tmp_path, after=2)
    batch = frame(600, 10)[["a", "b", "y"]]
    batch["y"] = np.random.default_rng(0).permutation(batch["y"])
    monitor.check(batch, at=week(0))
    now = week(0) + timedelta(hours=1)
    (seen,) = vm.Dashboard(tmp_path).state(now)["models"]
    assert seen["status"] == "watch" and "An alert opens after 2 failures in a row" in seen["said"]
    assert vm.Dashboard(tmp_path, after=1).state(now)["models"][0]["status"] == "alert"
    with pytest.raises(ValueError, match="1 or more"):
        vm.Dashboard(tmp_path, after=0)


@pytest.mark.parametrize("after, said", [(2, "One more good batch ends"), (3, "3 good batches")])
def test_it_tells_what_ends_an_alert(tmp_path, after, said):
    good, bad = frame(300, seed=0), frame(300, seed=1).assign(a=9.0)
    suite = vm.Suite("drift", [vm.FeatureDrift()])
    monitor = vm.Monitor(ds(good), history=tmp_path, after=after, suite=suite)
    for day in range(1, after + 1):
        monitor.check(ds(bad), at=f"2026-01-{day:02}")
    monitor.check(ds(good), at="2026-01-09")
    (model,) = vm.Dashboard(tmp_path).state(now=datetime(2026, 1, 9, tzinfo=timezone.utc))["models"]
    assert any(said in alert["text"] for alert in model["alerts"])


def test_it_sees_new_batches_and_damaged_files(tmp_path):
    board, history = vm.Dashboard(tmp_path / "runs"), vm.History(tmp_path / "runs")
    (empty,) = board.state()["models"]
    assert empty["status"] == "empty" and empty["said"] == "No batch has come yet"
    assert "<p>models: No batch has come yet.</p>" in vm.Dashboard({"models": tmp_path}).to_html()
    report = vm.integrity_suite().run(ds(frame(100, 1)))
    for k in range(3):
        history.add(report, at=week(k))
        assert len(board.state()["models"][0]["batches"]) == k + 1
    (tmp_path / "runs" / "damaged.json").write_text("{")
    assert board.state()["models"][0]["notes"] == ["1 file here can't be read."]
    names = vm.Dashboard({"One": history, "Two": tmp_path / "runs"}).state()["models"]
    assert [m["name"] for m in names] == ["One", "Two"]


def test_strange_settings_in_a_file_hide_no_model(tmp_path):
    vm.History(tmp_path).add(vm.integrity_suite().run(frame(200, 1)))
    (file,) = tmp_path.glob("*.json")
    run = json.loads(file.read_text(encoding="utf-8"))
    run["meta"]["monitor"] = {"every": "x", "after": "y", "escalate": "z", "watched": 3}
    file.write_text(json.dumps(run), encoding="utf-8")
    (model,) = vm.Dashboard(tmp_path).state()["models"]
    assert model["batches"] and not model["late"]


def test_a_slip_in_a_date_hides_nothing(tmp_path):
    history, report = vm.History(tmp_path), vm.integrity_suite().run(ds(frame(100, 1)))
    history.add(report, at=week(0))
    history.add(report, at=datetime(2062, 1, 1, tzinfo=timezone.utc))
    (model,) = vm.Dashboard(tmp_path).state(now=week(1))["models"]
    assert [b["date"] for b in model["batches"]] == ["05 Jan 2026"]


def test_states_are_those_of_each_run():
    def run(k, status):
        check = dict(key="drift", name="drift", summary="", status=status, weight=5)
        return {"at": week(k).isoformat(), "checks": [check]}

    runs = [run(k, s) for k, s in enumerate(["fail", "fail", "pass", "pass", "fail"])]
    each = list(alert_states(runs, Patience()))
    assert each == [alert_state(runs[: k + 1], Patience()) for k in range(5)]
    assert alert_state([], Patience()) == ([], [], {})


def test_the_page_holds_everything(runs, tmp_path):
    page = vm.Dashboard(runs, title="</script><b>Models").to_html()
    assert "<b>Models" not in page and page.count("<script>") == 1
    assert 'src="http' not in page and "broken" in page
    assert "iframe" in vm.Dashboard(runs)._repr_html_()
    saved = tmp_path / "status.html"
    assert main(["dashboard", "--history", str(runs), "--html", str(saved)]) == 0
    assert '"refresh":null' in saved.read_text(encoding="utf-8")
    assert main(["dashboard", "--history", str(tmp_path / "nowhere")]) == 2


@pytest.fixture
def site(runs):
    with server(vm.Dashboard(runs), "127.0.0.1", 0, refresh=5) as running:
        thread = threading.Thread(target=running.serve_forever, daemon=True)
        thread.start()
        yield f"http://127.0.0.1:{running.server_address[1]}"
        running.shutdown()


def ask(url, **headers):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(urllib.request.Request(url, headers=headers), timeout=20) as answer:
            return answer.status, answer.headers, answer.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read().decode()


def test_the_server_only_answers_what_it_should(site):
    code, headers, page = ask(site)
    assert code == 200 and '"refresh":5' in page
    policy = headers["Content-Security-Policy"]
    assert "default-src 'none'" in policy and "script-src 'sha256-" in policy
    code, _, text = ask(f"{site}/state")
    assert code == 200 and len(json.loads(text)["models"]) >= 2
    code, _, page = ask(f"{site}/trends?model=broken/Monitoring")
    assert code == 200 and "over time" in page
    for path in ("trends?model=other", "../setup.py", "broken/x.json", "favicon.ico"):
        assert ask(f"{site}/{path}")[0] == 404
    # A web site that leads its own name here gets nothing.
    assert ask(f"{site}/state", Host="evil.example")[0] == 403
    assert ask(f"{site}/state", Host="localhost:8765")[0] == 200
    with pytest.raises(ValueError, match="refresh"):
        server(None, "127.0.0.1", 0, refresh=0)
    with pytest.raises(ValueError, match="in use already"):
        server(None, "127.0.0.1", int(site.rsplit(":", 1)[1]), refresh=5)


def test_an_error_is_an_answer(tmp_path):
    class Broken:
        def state(self):
            raise OSError("the disk is gone")

    with server(Broken(), "127.0.0.1", 0, refresh=5) as running:
        threading.Thread(target=running.serve_forever, daemon=True).start()
        code, _, text = ask(f"http://127.0.0.1:{running.server_address[1]}/state")
        running.shutdown()
    assert code == 500 and json.loads(text)["error"] == "OSError: the disk is gone"


def test_batches_more_often_than_daily_have_a_time(tmp_path):
    batch, train = frame(300, 5)[["a", "b"]], ds(frame(800, 1), features=["a", "b"])
    monitor = vm.Monitor(train, history=tmp_path, every="1h", suite=vm.integrity_suite())
    for hour in range(3):
        monitor.check(
            batch, at=pd.Timestamp("2026-01-05 08:00", tz="UTC") + pd.Timedelta(hours=hour)
        )
    (model,) = vm.Dashboard(tmp_path).state(now=week(0) + timedelta(hours=11))["models"]
    assert ["Expected", "every hour"] in model["facts"]
    assert ["Last batch", "05 Jan 2026 10:00"] in model["facts"]

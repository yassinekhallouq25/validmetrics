"""MLflow, with a real server kept in a file. Skipped where MLflow is not installed."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

pytest.importorskip("mlflow")
import mlflow  # noqa: E402

import validmetrics as vm  # noqa: E402
from samples import frame01, pair01, weekly  # noqa: E402
from validmetrics.integrations import mlflow as link  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    # Explicit file URIs escape special characters such as # in Windows temp paths.
    client = mlflow.MlflowClient()
    # Keep artifact paths short enough for MLflow's temporary upload filenames.
    with TemporaryDirectory() as root:
        for i, name in enumerate(("churn", "churn, watched")):
            client.create_experiment(name, artifact_location=(Path(root) / str(i)).as_uri())
        mlflow.set_experiment("churn")
        client.create_registered_model("churn")
        yield client


def new_version(client):
    with mlflow.start_run() as run:
        mlflow.log_param("trees", 100)
    return client.create_model_version("churn", f"runs:/{run.info.run_id}/model", run.info.run_id)


def test_a_report_in_a_run(client):
    df = frame01(500).assign(y=lambda d: d["y"].map({0: "< 10 €", 1: "très bon"}))
    data = vm.Dataset(df.assign(p=df["y"]), "y", prediction="p")
    quality = vm.ClassificationQuality().expect("recall.< 10 €", vm.gte(0.5))
    report = vm.Suite("Mine", [quality]).run(data, about={"Model version": "churn 3"})
    run = client.get_run(link.log_report(report))
    assert run.info.status == "FINISHED" and run.data.tags["validmetrics.status"] == "pass"
    assert run.data.tags["validmetrics.Model version"] == "churn 3"
    limits = {k for k in run.data.metrics if "Quality" in k}
    assert limits == {"validmetrics/ClassificationQuality.recall._ 10 _"}
    files = {f.path for f in client.list_artifacts(run.info.run_id, "validmetrics")}
    assert files == {"validmetrics/report.html", "validmetrics/report.json"}
    with mlflow.start_run() as mine:
        assert link.log_report(report) == mine.info.run_id
        assert mlflow.active_run() is not None  # it is still yours


def test_only_a_model_that_passes_becomes_the_champion(client, model):
    cur, ref = pair01()
    good = vm.release_suite().run(cur, ref, model=model)
    assert good.passed, good
    first, second = new_version(client), new_version(client)
    assert link.release(good, "churn", first.version)
    bad = vm.release_suite().run(cur, ref)  # without a model, nothing can be said about it
    assert not link.release(bad, "churn", second.version)
    assert client.get_model_version_by_alias("churn", "champion").version == first.version
    for made, passed in ((first, "true"), (second, "false")):
        tags = client.get_model_version("churn", made.version).tags
        assert tags["validmetrics.passed"] == passed and tags["validmetrics.checked"]
        assert tags["validmetrics.run_id"] == made.run_id
    with pytest.raises(ValueError, match="churn 1, not churn 2"):
        link.release(good, "churn", second.version)


def test_a_reference_belongs_to_its_model(client, model):
    made = new_version(client)
    client.set_registered_model_alias("churn", "champion", made.version)
    with pytest.raises(ValueError, match="log_reference"):
        link.load_reference("churn")
    ref = vm.Reference(vm.Dataset(frame01(300), "y"), model)
    link.log_reference(ref, made.run_id)
    assert link.load_reference("churn").importance == ref.importance


def test_history_in_an_experiment(client, model):
    train = vm.Dataset(weekly(0, 2000), "y", datetime="when")
    for w, shift in enumerate((0, 0, 1, 1), 1):  # a job that starts from nothing each time
        runs = link.MlflowRuns("churn, watched")
        result = vm.Monitor(train, model=model, history=runs).check(weekly(w, shift=shift))
    assert "FeatureDrift" in [a.key for a in result.alerts]
    stored = vm.History(runs)
    assert len(stored) == 4 and [r["at"][:10] for r in stored.runs()][0] == "2026-01-18"
    assert len(vm.History(link.MlflowRuns("nothing yet"))) == 0


def test_classes_that_look_alike_to_mlflow_keep_their_own_numbers(client):
    df = frame01(500).assign(y=lambda d: d["y"].map({0: "< 10 €", 1: "> 10 €"}))
    df["p"] = "> 10 €"  # so one class is always found, and the other never
    quality = vm.ClassificationQuality()
    for name in ("< 10 €", "> 10 €"):
        quality = quality.expect(f"recall.{name}", vm.gte(0))
    report = vm.Suite("Mine", [quality]).run(vm.Dataset(df, "y", prediction="p"))
    run = client.get_run(link.log_report(report))
    found = {k.split(".")[-1]: v for k, v in run.data.metrics.items() if "recall" in k}
    assert len(found) == 2 and {*found.values()} == {0, 1}

"""Keep reports in MLflow, and let only a model that passed its checks go live.

Needs ``pip install validmetrics[mlflow]``.
"""

from __future__ import annotations

import json
import re
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional, Tuple

try:
    import mlflow
    from mlflow import MlflowClient
except ImportError:
    raise ImportError(
        "This needs MLflow. Install it with: pip install validmetrics[mlflow]"
    ) from None

from ..monitoring import Reference
from ..report import Report

FOLDER = "validmetrics"  # where the files go in a run
REFERENCE, RUN = "reference.json.gz", "run.json"


def log_report(report: Report, run_id: Optional[str] = None) -> str:
    """Add a report to a run of MLflow, and return the id of that run.

    It keeps the page, the results as JSON, the verdict as a tag, and the numbers that have a limit.
    A report can hold hundreds of others, which would bury those that matter.

    run_id: the run to add it to (default: the active one, or a new one)
    """
    run = report.to_dict()
    with _run(run_id, report.name) as run_id:
        _log_numbers(run, run_id)
        with tempfile.TemporaryDirectory() as folder:
            page, data = Path(folder, "report.html"), Path(folder, "report.json")
            report.save_html(page)
            report.to_json(data)
            for file in (page, data):
                MlflowClient().log_artifact(run_id, str(file), FOLDER)
    return run_id


def release(report: Report, name: str, version: Any, alias: str = "champion") -> bool:
    """Give a model version the alias when its report passed, and return whether it did.

    When it did not, the alias stays where it was, so that the model that is live now stays live.
    Either way, the report goes to the run of the model, and the tags of the version say what came
    out, when, and where to find it.

    report:  of the checks on this version, such as from ``release_suite()``
    name:    the registered model
    version: the version that was checked
    """
    client, version = MlflowClient(), str(version)
    model, this = client.get_model_version(name, version), f"{name} {version}"
    if report.about.setdefault("Model version", this) != this:
        raise ValueError(f"The report is about {report.about['Model version']}, not {this}")
    run_id = log_report(report, model.run_id or None)
    tags = {
        "status": report.status,
        "passed": str(report.passed).lower(),
        "checked": report.created.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "run_id": run_id,
    }
    for key, value in tags.items():
        client.set_model_version_tag(name, version, f"{FOLDER}.{key}", value)
    if report.passed:
        client.set_registered_model_alias(name, alias, version)
    return report.passed


def log_reference(reference: Reference, run_id: Optional[str] = None) -> str:
    """Keep a reference in the run of its model. It holds rows of your data, and whoever can see
    the run can read them. Returns the id of the run."""
    with _run(run_id, "Reference") as run_id, tempfile.TemporaryDirectory() as folder:
        file = reference.save(Path(folder, REFERENCE))
        MlflowClient().log_artifact(run_id, str(file), FOLDER)
    return run_id


def load_reference(name: str, alias: str = "champion") -> Reference:
    """The reference of the model version with this alias, so that model and reference always
    belong together."""
    model = MlflowClient().get_model_version_by_alias(name, alias)
    if not model.run_id:
        raise ValueError(f"{name} {model.version} belongs to no run, so it has no reference")
    with tempfile.TemporaryDirectory() as folder:
        try:
            file = MlflowClient().download_artifacts(model.run_id, f"{FOLDER}/{REFERENCE}", folder)
        except Exception as e:  # each kind of storage has its own
            why = f"Can't read a reference in the run of {name} {model.version}. "
            raise ValueError(f"{why}Add one with log_reference(reference, run_id)") from e
        return Reference.load(file)


class MlflowRuns:
    """Keeps the results of batches in an experiment instead of a folder, for jobs that run on
    another machine each time: ``Monitor(..., history=MlflowRuns("churn monitoring"))``."""

    def __init__(self, experiment: str):
        self.experiment = experiment
        self._texts: dict = {}  # a run never changes, so each is only fetched once

    def __str__(self) -> str:
        return f"the experiment {self.experiment!r} of MLflow"

    def write(self, name: str, text: str) -> str:
        found = mlflow.get_experiment_by_name(self.experiment)
        where = found.experiment_id if found else mlflow.create_experiment(self.experiment)
        client, run = MlflowClient(), json.loads(text)
        run_id = client.create_run(where, run_name=name).info.run_id
        # Last, because only a run with this text counts as complete.
        _log_numbers(run, run_id)
        client.set_tag(run_id, f"{FOLDER}.at", run["at"])
        client.log_text(run_id, text, f"{FOLDER}/{RUN}")
        client.set_tag(run_id, f"{FOLDER}.kept", "true")
        client.set_terminated(run_id)
        self._texts[run_id] = text
        return run_id

    def read(self) -> Iterator[Tuple[str, str]]:
        found = mlflow.get_experiment_by_name(self.experiment)
        if found is None:
            return
        client, token = MlflowClient(), None
        kept = f"tags.`{FOLDER}.kept` = 'true'"
        while True:
            page = client.search_runs([found.experiment_id], kept, page_token=token)
            for run in page:
                run_id = run.info.run_id
                if run_id not in self._texts:
                    self._texts[run_id] = _text(client, run_id)
                yield f"run {run_id}", self._texts[run_id]
            token = page.token
            if not token:
                return


# ---- shared ----


@contextmanager
def _run(run_id: Optional[str], name: str):
    """The id of a run to write to. A new one is ended again."""
    active = mlflow.active_run()
    if run_id or active:
        yield run_id or active.info.run_id
        return
    with mlflow.start_run(run_name=name) as new:
        yield new.info.run_id


def _log_numbers(run: dict, run_id: str):
    """What the page of a run in MLflow shows at once: the verdict, and each number with a limit."""
    client, now = MlflowClient(), int(datetime.now(timezone.utc).timestamp() * 1000)
    client.set_tag(run_id, f"{FOLDER}.status", run["status"])
    client.set_tag(run_id, f"{FOLDER}.version", run["version"])
    for key, value in ((run.get("meta") or {}).get("about") or {}).items():
        client.set_tag(run_id, f"{FOLDER}.{_allowed(key)}", value)
    numbers = {status: n for status, n in run["counts"].items()}
    for c in run["checks"]:
        for limit in c["conditions"]:
            if isinstance(limit["value"], (int, float)):
                numbers[f"{c['key']}.{limit['metric']}"] = limit["value"]
    for name, value in zip(_all_allowed(numbers), numbers.values()):
        client.log_metric(run_id, f"{FOLDER}/{name}", float(value), now)


def _all_allowed(names: Iterable[str]) -> list:
    """Allowed names, no two of them equal. '< 10 €' and '> 10 €' would both be '_ 10 _', and the
    second number would take the place of the first."""
    out: dict = {}
    for name in map(_allowed, names):
        one, k = name, 1
        while one in out:
            k += 1
            one = f"{name[:190]}_{k}"
        out[one] = True
    return [*out]


def _allowed(name: str) -> str:
    """A name without the characters that MLflow refuses, such as those of a class '< 10 €'."""
    return re.sub(r"[^\w.\- /]", "_", name, flags=re.ASCII)[:200]


def _text(client, run_id: str) -> str:
    with tempfile.TemporaryDirectory() as folder:
        file = client.download_artifacts(run_id, f"{FOLDER}/{RUN}", folder)
        return Path(file).read_text(encoding="utf-8")

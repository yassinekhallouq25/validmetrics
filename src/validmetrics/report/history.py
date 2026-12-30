"""Keep the results of many runs, one text for each."""

from __future__ import annotations

import json
import re
import warnings
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, List, Optional, Tuple, Union

import pandas as pd

from ..calc.dates import utc
from .export import as_run, tags_of
from .levels import levels_of
from .locks import alone
from .page import iframe, render, save_text
from .report import Report
from .trends import over_time


class Folder:
    """Keeps texts as files. Anything else with these two methods can take its place in a
    ``History``, such as ``integrations.mlflow.MlflowRuns``."""

    def __init__(self, path):
        self.path = Path(path)
        self._summaries = {}

    def __str__(self) -> str:
        return str(self.path)

    def write(self, name: str, text: str) -> Path:
        """One new file, also when two runs share a name."""
        self.path.mkdir(parents=True, exist_ok=True)
        n = 0
        while True:
            target = self.path / (f"{name}.json" if n == 0 else f"{name}-{n}.json")
            try:
                with open(target, "x", encoding="utf-8") as f:
                    f.write(text)
                return target
            except FileExistsError:
                n += 1

    def monitoring_runs(self, name):
        """Cache only the fields needed to reconstruct alerts and batch baselines."""
        updated = {}
        for path in sorted(self.path.glob("*.json")):
            stat = path.stat()
            stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
            if path in self._summaries and self._summaries[path][0] == stamp:
                updated[path] = self._summaries[path]
                continue
            try:
                run = as_run(json.loads(path.read_text(encoding="utf-8")))
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise ValueError(f"Unreadable history: {path} ({exc})") from exc
            fields = ("key", "id", "status", "original_status", "name", "certain", "lacks")
            summary = {k: run[k] for k in ("at", "local", "name", "created", "tags") if k in run}
            summary["checks"] = [
                {**{k: c.get(k) for k in fields}, "levels": levels_of(c)} for c in run["checks"]
            ]
            meta = run.get("meta") or {}
            summary["meta"] = {k: meta.get(k) for k in ("newest", "current_rows", "size_key")}
            updated[path] = stamp, summary
        self._summaries = updated
        return _latest([r for _, r in updated.values() if r["name"] == name])

    def read(self) -> Iterator[Tuple[str, str]]:
        """(where it is, the text) of each."""
        for p in sorted(self.path.glob("*.json")):
            yield str(p), p.read_text(encoding="utf-8", errors="replace")


class History:
    """Summaries of many runs, one small JSON text each. Holds no raw data.

    history = vm.History("runs")
    history.add(report)
    history.save_html("trends.html")
    """

    def __init__(self, store):
        """store: a folder, or something else that keeps texts (see ``Folder``)"""
        self.store = store if hasattr(store, "write") and hasattr(store, "read") else Folder(store)

    def exclusive(self):
        """For ``with``: one monitor at a time, so that each of them sees what the others found.
        Only a folder can be locked."""
        if isinstance(self.store, Folder):
            return alone(self.store.path / ".monitor.lock")
        return nullcontext()

    # ---- storing ----

    def add(
        self, report: Report, at: Union[datetime, str, None] = None, tags: Optional[dict] = None
    ):
        """Store a report. ``at`` is the time the batch belongs to, such as "2024-03-01" (default:
        when it ran). The pages show it in its own time zone."""
        when = report.created.astimezone() if at is None else utc(at).floor("us").to_pydatetime()
        entry = report.to_dict()
        entry["at"], entry["tags"] = when.isoformat(), tags or {}
        when = when.astimezone(timezone.utc)
        text = json.dumps(entry, ensure_ascii=False, allow_nan=False)
        slug = re.sub(r"[^a-z0-9]+", "-", report.name.lower()).strip("-") or "run"
        return self.store.write(f"{when.strftime('%Y%m%dT%H%M%S%f')}-{slug}", text)

    # ---- reading ----

    def runs(self, name: Optional[str] = None, *, strict=False) -> List[dict]:
        """Stored runs, oldest first. ``name`` keeps only runs of that suite."""
        out = []
        for place, run in self._each():
            if isinstance(run, dict):
                out.append(run)
                continue
            why = f"{type(run).__name__}: {run}"
            if strict:
                raise ValueError(f"Unreadable history: {place} ({why})") from run
            warnings.warn(f"Left out {place}, which can't be read ({why})", stacklevel=2)
        return sorted((r for r in out if name in (None, r["name"])), key=lambda r: r["at"])

    def _each(self) -> Iterator[tuple]:
        """(where it is, the run) of each, or the error in place of a run that can't be read. One
        bad file must not hide all others."""
        for place, text in self.store.read():
            try:
                yield place, as_run(json.loads(text))
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                yield place, e

    def readable(self) -> tuple:
        """(what ``latest`` returns, how many runs can't be read), for a page that says so itself"""
        runs = [run for _, run in self._each()]
        good = [r for r in runs if isinstance(r, dict)]
        return _latest(good), len(runs) - len(good)

    def latest(self, name: Optional[str] = None, *, strict=False) -> List[dict]:
        """One run per date, oldest first. A second one for the same date takes the place of the
        first, so a job can safely run again. With other ``tags``, both of them stay."""
        return _latest(self.runs(name, strict=strict))

    def monitoring_runs(self, name):
        """Compact history for a monitor. Other backends use the normal strict reader."""
        if type(self.store) is Folder:
            return self.store.monitoring_runs(name)
        return self.latest(name, strict=True)

    def __len__(self) -> int:
        return sum(1 for _ in self.store.read())

    def to_frame(self, name: Optional[str] = None) -> pd.DataFrame:
        """One row per run, check and numeric metric. ``tags`` tells runs of one date apart."""
        rows = [
            (pd.Timestamp(r["at"]), r["name"], c["key"], c["status"], k, v, tags_of(r))
            for r in self.latest(name)
            for c in r["checks"]
            for k, v in c["metrics"].items()
            if isinstance(v, (int, float))
        ]
        columns = ["at", "suite", "check", "status", "metric", "value", "tags"]
        return pd.DataFrame(rows, columns=columns)

    # ---- drawing ----

    def to_html(self, name: Optional[str] = None) -> str:
        return render(self._payload(name))

    def save_html(self, path, name: Optional[str] = None) -> str:
        return save_text(self.to_html(name), path)

    def _repr_html_(self) -> str:
        return iframe(render(self._payload(None, compact=True)), 640)

    def _payload(self, name: Optional[str], compact: bool = False) -> dict:
        runs = self.latest(name)
        if not runs:
            raise ValueError(f"No runs stored in {self.store}")
        return over_time(runs, compact)


def _latest(runs):
    by_date = {}
    for r in sorted(runs, key=lambda r: r.get("created", "")):
        tags = json.dumps(r.get("tags") or {}, sort_keys=True)
        by_date[r["name"], r["at"], tags] = r
    return sorted(by_date.values(), key=lambda r: r["at"])

"""Keep the results of many runs, one text for each."""

from __future__ import annotations

import json
import re
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import pandas as pd

from .export import as_run
from .page import iframe, render, save_page
from .report import Report
from .trends import over_time


class Folder:
    """Keeps texts as files. Anything else with these two methods can take its place in a
    ``History``, such as ``integrations.mlflow.MlflowRuns``."""

    def __init__(self, path):
        self.path = Path(path)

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

    # ---- storing ----

    def add(self, report: Report, at: Optional[datetime] = None, tags: Optional[dict] = None):
        """Store a report. ``at`` is the time the batch belongs to (default: when it ran). The pages
        show it in its own time zone."""
        when = at or report.created.astimezone()
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        entry = report.to_dict()
        entry["at"], entry["tags"] = when.isoformat(), tags or {}
        when = when.astimezone(timezone.utc)
        text = json.dumps(entry, ensure_ascii=False, allow_nan=False)
        slug = re.sub(r"[^a-z0-9]+", "-", report.name.lower()).strip("-") or "run"
        return self.store.write(f"{when.strftime('%Y%m%dT%H%M%S%f')}-{slug}", text)

    # ---- reading ----

    def runs(self, name: Optional[str] = None) -> List[dict]:
        """Stored runs, oldest first. ``name`` keeps only runs of that suite."""
        out = []
        for place, text in self.store.read():
            try:
                out.append(as_run(json.loads(text)))
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                # One bad file must not hide all others.
                why = f"{type(e).__name__}: {e}"
                warnings.warn(f"Left out {place}, which can't be read ({why})", stacklevel=2)
        return sorted((r for r in out if name in (None, r["name"])), key=lambda r: r["at"])

    def latest(self, name: Optional[str] = None) -> List[dict]:
        """One run per date, oldest first. A second one for the same date takes the place of the
        first, so a job can safely run again. With other ``tags``, both of them stay."""
        by_date = {}
        for r in sorted(self.runs(name), key=lambda r: r.get("created", "")):
            tags = json.dumps(r.get("tags") or {}, sort_keys=True)
            by_date[r["name"], r["at"], tags] = r
        return sorted(by_date.values(), key=lambda r: r["at"])

    def __len__(self) -> int:
        return sum(1 for _ in self.store.read())

    def to_frame(self, name: Optional[str] = None) -> pd.DataFrame:
        """One row per date, check and numeric metric."""
        rows = [
            (pd.Timestamp(r["at"]), r["name"], c["key"], c["status"], k, v)
            for r in self.latest(name)
            for c in r["checks"]
            for k, v in c["metrics"].items()
            if isinstance(v, (int, float))
        ]
        return pd.DataFrame(rows, columns=["at", "suite", "check", "status", "metric", "value"])

    # ---- drawing ----

    def to_html(self, name: Optional[str] = None) -> str:
        return render(self._payload(name))

    def save_html(self, path, name: Optional[str] = None) -> str:
        return save_page(self.to_html(name), path)

    def _repr_html_(self) -> str:
        return iframe(render(self._payload(None, compact=True)), 640)

    def _payload(self, name: Optional[str], compact: bool = False) -> dict:
        runs = self.latest(name)
        if not runs:
            raise ValueError(f"No runs stored in {self.store}")
        return over_time(runs, compact)

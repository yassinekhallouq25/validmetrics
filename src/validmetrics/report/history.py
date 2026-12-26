"""Keep the results of many runs, one file for each."""

from __future__ import annotations

import json
import re
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import pandas as pd

from .export import as_run
from .page import iframe, render, save_page
from .report import Report
from .trends import over_time


class History:
    """A folder of run summaries, one small JSON file each. Holds no raw data.

    history = vm.History("runs")
    history.add(report)
    history.save_html("trends.html")
    """

    def __init__(self, path):
        self.path = Path(path)

    # ---- storing ----

    def add(
        self, report: Report, at: Optional[datetime] = None, tags: Optional[dict] = None
    ) -> Path:
        """Store a report. ``at`` is the time the batch belongs to (default: when it ran)."""
        when = at or report.created
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        when = when.astimezone(timezone.utc)
        entry = report.to_dict()
        entry["at"], entry["tags"] = when.isoformat(), tags or {}
        return self._write(entry, when, report.name)

    def _write(self, entry: dict, when: datetime, name: str) -> Path:
        """One new file per run, also when two runs share a time and a name."""
        self.path.mkdir(parents=True, exist_ok=True)
        text = json.dumps(entry, ensure_ascii=False, allow_nan=False)  # before a file is there
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "run"
        base = f"{when.strftime('%Y%m%dT%H%M%S%f')}-{slug}"
        n = 0
        while True:
            target = self.path / (f"{base}.json" if n == 0 else f"{base}-{n}.json")
            try:
                with open(target, "x", encoding="utf-8") as f:
                    f.write(text)
                return target
            except FileExistsError:
                n += 1

    # ---- reading ----

    def runs(self, name: Optional[str] = None) -> List[dict]:
        """Stored runs, oldest first. ``name`` keeps only runs of that suite."""
        out = []
        for p in sorted(self.path.glob("*.json")):
            try:
                out.append(as_run(json.loads(p.read_text(encoding="utf-8"))))
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                # One bad file must not hide all others.
                why = f"{type(e).__name__}: {e}"
                warnings.warn(f"Left out {p}, which can't be read ({why})", stacklevel=2)
        return sorted((r for r in out if name in (None, r["name"])), key=lambda r: r["at"])

    def __len__(self) -> int:
        return len(list(self.path.glob("*.json")))

    def to_frame(self, name: Optional[str] = None) -> pd.DataFrame:
        """One row per run, check and numeric metric."""
        rows = [
            (pd.Timestamp(r["at"]), r["name"], c["key"], c["status"], k, v)
            for r in self.runs(name)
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
        runs = self.runs(name)
        if not runs:
            raise ValueError(f"No runs stored in {self.path}")
        return over_time(runs, compact)

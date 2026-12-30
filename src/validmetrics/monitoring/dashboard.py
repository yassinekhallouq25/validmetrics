"""A page that shows how all models are doing now, and keeps itself up to date."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, NamedTuple, Optional

import pandas as pd

from ..calc.dates import length_of_time, names_of_dates, utc, written
from ..core import ERROR, FAIL, INFO, PASS, SKIP, WARN, CheckResult
from ..report import History
from ..report.export import as_condition, tags_of
from ..report.gauges import gauges
from ..report.history import Folder
from ..report.page import iframe, render_dashboard, save_text
from ..report.reasons import reason
from ..wording import fmt_value, numbered, plural, some
from .alerts import Patience, alert_states, is_softened
from .monitor import last_possible, overdue_among

SHOWN = 40  # batches on the timeline of a model
CHARTS = 4
# What the small charts show, the most telling first: {check: its metrics}. The first one that has a
# limit is taken.
TELLING = {
    "ClassificationQuality": ("f1", "roc_auc"),
    "RegressionQuality": ("rmse", "mae", "r2"),
    "MultilabelQuality": ("f1",),
    "FeatureDrift": ("drifted_importance", "drifted_share"),
    "PredictionDrift": ("strength",),
    "NewMissingValues": ("max_rise",),
    "MissingValues": ("max_missing",),
    "LabelDrift": ("strength",),
    "MultivariateDrift": ("domain_auc",),
}
WORST = (FAIL, ERROR, WARN, PASS, INFO, SKIP)


class Dashboard:
    """How all models are doing now, on one page.

    vm.Dashboard("runs").serve()                    # a page that keeps itself up to date
    vm.Dashboard("runs").save_html("status.html")   # as it is now, in one file

    It reads the folder that a ``Monitor`` writes its results to, and changes nothing there. When
    each model has a folder of its own in ``runs``, all of them are on the page.
    """

    def __init__(
        self,
        history="runs",
        *,
        every: Optional[str] = None,
        after: Optional[int] = None,
        title: str = "Models in production",
    ):
        """history: a folder, a folder with one for each model, a ``History``, or a dict with a name
                 for each of these
        every:   how often a batch comes, such as "7D". A ``Monitor`` that knows it has stored it
        after:   failures in a row before an alert. Without it, as in the ``Monitor``, or 2
        """
        if after is not None and after < 1:
            raise ValueError("after must be 1 or more")
        self.every = None if every is None else length_of_time(every)
        self.after, self.title = after, title
        self._given = history if isinstance(history, dict) else {None: history}
        self._known: dict = {}  # the runs of each folder, as long as no file changes
        self._lock = threading.Lock()

    def state(self, now: Optional[datetime] = None) -> dict:
        """Everything on the page, as plain data."""
        now = now or datetime.now(timezone.utc)
        with self._lock:
            found = [m for name, store in self._stores() for m in self._models(name, store, now)]
        found.sort(key=lambda m: _URGENCY.index(m["status"]))
        names = numbered([m["name"] for m in found])
        return {
            "title": self.title,
            "at": now.astimezone().isoformat(timespec="seconds"),
            "models": [{**m, "name": name} for m, name in zip(found, names)],
        }

    def serve(self, port: int = 8765, host: str = "127.0.0.1", *, refresh: float = 15) -> None:
        """Show the page at http://127.0.0.1:8765 until you press Ctrl+C.

        host:    only this computer can open the page. "0.0.0.0" lets everybody in your network
                 read it, without a password
        refresh: the seconds after which an open page asks for news
        """
        from .server import serve

        serve(self, host, port, refresh)

    def to_html(self) -> str:
        """The page as it is now. It doesn't change any more."""
        return render_dashboard({**self.state(), "refresh": None})

    def save_html(self, path) -> str:
        return save_text(self.to_html(), path)

    def _repr_html_(self) -> str:
        return iframe(self.to_html(), 640)

    def trends(self, key: str) -> Optional[str]:
        """The page with all batches of one model. None when there is no such model."""
        for name, store in self._stores():
            for suite in {r["name"] for r in self._read(store)[0]}:
                if _key(name, suite) == key:
                    return store.to_html(suite)
        return None

    # ---- where the results are ----

    def _stores(self) -> list:
        """(name, history) for each, also when a folder holds one folder for each model."""
        out = []
        for name, given in self._given.items():
            if isinstance(given, History) or hasattr(given, "read"):
                store = given if isinstance(given, History) else History(given)
                out.append((str(name or store.store), store))
                continue
            path = Path(given)
            own = any(path.glob("*.json"))
            inside = [p for p in sorted(path.glob("*")) if p.is_dir() and any(p.glob("*.json"))]
            if own or not inside:
                out.append((str(name or path.resolve().name), History(path)))
            out += [(f"{name}/{p.name}" if name else p.name, History(p)) for p in inside]
        return out

    def _read(self, store: History) -> tuple:
        """(the runs of a history, how many files can't be read). Reads a folder only when a file
        in it changed."""
        if not isinstance(store.store, Folder):
            return store.readable()
        path = store.store.path
        stamp = tuple(sorted((p.name, *_stamp(p)) for p in path.glob("*.json")))
        known = self._known.get(path)
        if known is None or known[0] != stamp:
            known = self._known[path] = stamp, store.readable()
        return known[1]

    def _models(self, name: str, store: History, now: datetime) -> list:
        runs, lost = self._read(store)
        suites = list(dict.fromkeys(r["name"] for r in runs))
        if not suites:
            if lost:
                return [_empty(name, f"{plural(lost, 'file')} here can't be read")]
            return [_empty(name, "No batch has come yet")]
        out = []
        for suite in suites:
            mine = [r for r in runs if r["name"] == suite]
            model = _Model(mine, self.every, self.after, now).page()
            called = f"{name}, {suite}" if len(suites) > 1 else name
            notes = [f"{plural(lost, 'file')} here can't be read."] if lost else []
            out.append({"key": _key(name, suite), "name": called, **model, "notes": notes})
        return out


_URGENCY = ("alert", "late", "watch", "fine", "empty")


def _key(name: str, suite: str) -> str:
    return f"{name}/{suite}"


def _stamp(path: Path) -> tuple:
    try:
        stat = path.stat()
    except OSError:  # it was there a moment ago
        return 0, 0
    return stat.st_mtime_ns, stat.st_size


def _empty(name: str, said: str) -> dict:
    return {
        "key": _key(name, ""),
        "name": name,
        "status": "empty",
        "said": said,
        "late": "",
        "alerts": [],
        "batches": [],
        "charts": [],
        "notes": [],
        "facts": [],
    }


class _Settings(NamedTuple):
    """How a model is watched. A ``Monitor`` stores this with every batch."""

    every: Optional[pd.Timedelta]
    patience: Patience
    watched: Optional[set]  # the names of the checks that can raise an alert. None for all

    @classmethod
    def of(cls, run: dict, every, after) -> _Settings:
        known = (run.get("meta") or {}).get("monitor")
        known = known if isinstance(known, dict) else {}
        # One file that somebody changed by hand must not hide all models.
        names = "every", "after", "escalate", "watched"
        seconds, failures, softened, watched = (known.get(k) for k in names)
        if every is None and isinstance(seconds, (int, float)) and seconds > 0:
            every = pd.Timedelta(seconds=seconds)
        if after is None:
            after = failures if isinstance(failures, int) and failures > 0 else 2
        escalate = softened if isinstance(softened, int) and softened > 0 else None
        watched = set(watched) if watched and isinstance(watched, list) else None
        return cls(every, Patience(after, escalate), watched)


class _Model:
    """The batches of one model, and what to say about them."""

    def __init__(self, runs: List[dict], every, after, now: datetime):
        self.settings = _Settings.of(runs[-1], every, after)
        # A slip in a date, such as 2062, must not hide all batches after it.
        end = last_possible(self.settings.every, now)
        self.runs = [r for r in runs if utc(r["at"]) <= end] or runs
        self.late = ""
        if self.settings.every is not None:
            self.late = overdue_among(runs, self.settings.every, now)
        settings = self.settings.patience, self.settings.watched
        # (the alerts, the names of those that ended, those that are open) with each batch
        self.alerts = list(alert_states(self.runs, *settings))

    def _date(self, when) -> str:
        when = datetime.fromisoformat(when) if isinstance(when, str) else when
        return written(when, self.settings.every)

    def page(self) -> dict:
        last = len(self.runs) - 1
        alerts, _, unresolved = self.alerts[last]
        active = {a.key for a in alerts}
        checks = {c["key"]: c for c in self.runs[-1]["checks"]}
        opened = [
            _alert(a.name, a.summary, self._date(a.since), a.runs, checks.get(a.key))
            for a in alerts
        ]
        for key, (name, since) in unresolved.items():
            if key not in active:
                check = checks.get(key) or {"status": SKIP}
                said, after = "It did not fail this time. ", self.settings.patience.after
                if after > 2:
                    said += f"{after} good batches in a row end this alert."
                else:
                    said += "One more good batch ends this alert."
                if check["status"] in (SKIP, ERROR):
                    said = "It could not be judged this time, so this alert stays open."
                elif is_softened(check):
                    said = "It is still beyond its usual limit, and only warns. This alert ends "
                    said += "when it is fine, or back to how it was before."
                opened.append(_alert(name, said, self._date(since), 0, checks.get(key)))
        waiting = [
            c["name"]
            for c in self.runs[-1]["checks"]
            if c["status"] in (FAIL, ERROR) and c["key"] not in unresolved
        ]
        status, said = self._verdict(len(opened), waiting)
        start = max(0, last + 1 - SHOWN)
        names = names_of_dates([datetime.fromisoformat(r["local"]) for r in self.runs[start:]])
        names = numbered(names)
        return {
            "status": status,
            "said": said,
            "late": self.late,
            "alerts": opened,
            "facts": self._facts(),
            "batches": [self._batch(start + i, name) for i, name in enumerate(names)],
            "charts": self._charts(start, names),
        }

    def _verdict(self, alerts: int, waiting: list) -> tuple:
        """(how urgent it is, a sentence)"""
        if alerts:
            return "alert", plural(alerts, "open alert")
        if self.late:
            return "late", "The next batch is late"
        if waiting:
            after = f"An alert opens after {self.settings.patience.after} failures in a row"
            return "watch", f"{some(waiting)} failed. {after}"
        warned = sum(c["status"] == WARN for c in self.runs[-1]["checks"])
        if warned:
            needs = "needs" if warned == 1 else "need"
            return "fine", f"No alerts. {plural(warned, 'check')} {needs} a look"
        return "fine", "No alerts"

    def _facts(self) -> list:
        run = self.runs[-1]
        meta = run.get("meta") or {}
        facts = [["Last batch", self._date(run["local"])]]
        if meta.get("current_rows") is not None:
            facts.append(["Rows", f"{meta['current_rows']:,}"])
        facts.append(["Batches", f"{len(self.runs):,}"])
        every = self.settings.every
        if every is not None:
            facts.append(["Expected", f"every {_length(every)}"])
        about = meta.get("about")
        if isinstance(about, dict):
            facts += [[str(k), str(v)] for k, v in about.items()]
        return facts

    def _batch(self, i: int, name: str) -> dict:
        """One batch on the timeline, with what was found in it."""
        run = self.runs[i]
        alerts, ended, _ = self.alerts[i]
        found = [c for c in run["checks"] if c["status"] in (FAIL, ERROR, WARN)]
        found.sort(key=lambda c: (WORST.index(c["status"]), -c.get("weight", 5)))
        said = {c["status"] for c in run["checks"]}
        rows = (run.get("meta") or {}).get("current_rows")
        return {
            "name": name,
            "date": self._date(run["local"]),
            "tags": tags_of(run),
            "status": next((s for s in WORST if s in said), SKIP),
            "rows": None if rows is None else f"{rows:,}",
            "passed": sum(c["status"] == PASS for c in run["checks"]),
            "new": [a.name for a in alerts if a.is_new],
            "ended": ended,
            "found": [
                {"name": c["name"], "status": c["status"], "text": c["summary"]} for c in found
            ],
        }

    # ---- charts ----

    def _charts(self, start: int, names: list) -> list:
        """The numbers that tell most, over the same batches as the timeline."""
        out: List[dict] = []
        shown = self.runs[start:]
        for check, metrics in TELLING.items():
            key = next((c["key"] for r in shown for c in r["checks"] if c["id"] == check), None)
            charts = [_chart(shown, key, metric, names) for metric in metrics] if key else []
            charts = sorted(filter(None, charts), key=lambda c: c["limit"] is None)
            out += charts[:1]
        return out[:CHARTS]


def _alert(name: str, said: str, since: str, failures: int, check: Optional[dict]) -> dict:
    return {
        "name": name,
        "text": said,
        "since": since,
        "failures": failures,  # 0 when it did not fail this time
        "why": reason((check or {}).get("id", "")),
    }


def _chart(runs: list, key: str, metric: str, names: list) -> Optional[dict]:
    """One metric over the batches, next to the reference and its limit."""
    of_runs: List[Any] = [next((c for c in r["checks"] if c["key"] == key), None) for r in runs]
    known = [c for c in of_runs if c and isinstance(c["metrics"].get(metric), (int, float))]
    if not known:
        return None
    last = known[-1]
    label, fmt = last["labels"].get(metric) or (metric, "num")

    def values(name):
        found = [(c or {"metrics": {}})["metrics"].get(name) for c in of_runs]
        return [v if isinstance(v, (int, float)) else None for v in found]

    now, before = values(metric), values(f"reference_{metric}")
    limit = _limit_of(last, metric)
    return {
        "title": f"{last['name']} strength" if metric == "strength" else label,
        "fmt": fmt,
        "names": names,
        "values": now,
        "texts": [None if v is None else fmt_value(v, fmt) for v in now],
        "reference": before if any(v is not None for v in before) else None,
        "statuses": [_status_of(c, metric) for c in of_runs],
        "limit": limit,
        "latest": fmt_value(now[-1], fmt) if now[-1] is not None else "n/a",
    }


def _judged(check: dict, metric: str) -> Optional[dict]:
    """The limits of one metric in a stored result, as in the report."""
    conditions = [as_condition(c) for c in check["conditions"] if c["metric"] == metric]
    if not conditions:
        return None
    parts = check["id"], check["name"], check["group"], check["status"]
    return gauges(CheckResult(*parts, metrics=check["metrics"], conditions=conditions))[0]


def _status_of(check: Optional[dict], metric: str) -> Optional[str]:
    judged = check and _judged(check, metric)
    return judged["status"] if judged else None


def _limit_of(check: dict, metric: str) -> Optional[dict]:
    judged = _judged(check, metric)
    if not judged:
        return None
    ends = [
        x
        for c in check["conditions"]
        if c["metric"] == metric
        for x in (c.get("low"), c.get("high"))
        if isinstance(x, (int, float))
    ]
    return {"text": judged["limit"].split(" (")[0], "at": ends[0] if ends else None}


def _length(every: pd.Timedelta) -> str:
    """Such as "7 days" or "12 hours"."""
    for unit, seconds in (("day", 86400), ("hour", 3600), ("minute", 60)):
        n = every.total_seconds() / seconds
        if n >= 1:
            return unit if n == 1 else f"{n:g} {unit}s"
    return f"{every.total_seconds():g} seconds"

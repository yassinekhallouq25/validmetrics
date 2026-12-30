"""Many runs of a suite as one page: what changed, and each number over time."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import List, Optional

from ..calc.dates import names_of_dates
from ..checks.model.base import counts_rows
from ..core import ERROR, FAIL, INFO, PASS, SKIP, WARN, CheckResult
from ..display import blocks as B
from ..wording import Names, fmt_value, listed, numbered
from .export import as_condition, tags_of
from .gauges import figures, gauges, zones
from .reasons import reason

LEVEL = {FAIL: 2, ERROR: 2, WARN: 1, PASS: 0, INFO: 0}  # how serious a result is
QUIET = {"coverage": 1, "disguised_rows": 0}  # a number that is always this needs no chart


def over_time(runs: List[dict], compact: bool = False) -> dict:
    """What the page needs to show runs of one suite, the oldest first."""
    suites = sorted({r["name"] for r in runs})
    if len(suites) > 1:
        raise ValueError(f"Several suites are stored here; pass name= one of {suites}")
    stamps = [datetime.fromisoformat(r["local"]) for r in runs]
    ticks = _names_of_runs(runs, stamps)
    # Every run judges another batch, but often against the same reference.
    known = {(r.get("meta") or {}).get("reference_name") for r in runs}
    called = Names(None, known.pop() if len(known) == 1 else None)
    by_key: dict = {}
    for i, r in enumerate(runs):
        for c in r["checks"]:
            by_key.setdefault(c["key"], {})[i] = c
    return {
        "title": f"{runs[-1]['name']} over time",
        "facts": [
            ["Runs", str(len(runs))],
            ["First", stamps[0].strftime("%d %b %Y")],
            ["Latest", stamps[-1].strftime("%d %b %Y")],
        ],
        "checks": [_trend_page(seen, ticks, called) for seen in by_key.values()],
        "mode": "history",
        "alone": False,
        "features": {},
        "story": _news(by_key, ticks),
        "doubts": [],
        "names": [called.of("current"), called.of("reference")],
        "compact": compact,
    }


def _names_of_runs(runs: List[dict], stamps: List[datetime]) -> list:
    """The date of each run, with its tags where another one has the same date."""
    names = names_of_dates(stamps)
    runs_of = Counter(names)
    return numbered(
        [
            f"{name} ({tags_of(run)})" if runs_of[name] > 1 and run.get("tags") else name
            for name, run in zip(names, runs)
        ]
    )


def _step(seen: dict, last: int) -> int:
    """How much worse the latest result of a check is than the one before. Below 0 is better."""
    was, now = (seen.get(i, {}).get("status", SKIP) for i in (last - 1, last))
    return 0 if SKIP in (was, now) else LEVEL[now] - LEVEL[was]


def _news(by_key: dict, ticks: list) -> list:
    """What changed since the run before, as parts of a text (see ``story``)."""
    last = len(ticks) - 1
    if not last:
        return []
    groups: dict = {}  # (one check does this, several do this): their names and addresses
    for seen in by_key.values():
        step, c = _step(seen, last), seen.get(last)
        if step > 0:
            said = {
                FAIL: ("now fails", "now fail"),
                ERROR: ("could not run", "could not run"),
                WARN: ("now needs a look", "now need a look"),
            }[c["status"]]
        elif step < 0 and c["status"] == WARN:
            said = "no longer fails, but needs a look", "no longer fail, but need a look"
        elif step < 0:
            said = "is fine again", "are fine again"
        else:
            continue
        groups.setdefault((step < 0, said), []).append([c["name"], c["key"]])
    if not groups:
        return [f"Nothing changed since {ticks[-2]}."]
    out: list = []
    for better in (False, True):
        clauses = [
            [*listed(_shorter(names)), " " + (one if len(names) == 1 else many)]
            for (good, (one, many)), names in groups.items()
            if good == better
        ]
        if clauses:
            out += [" " if out else f"Since {ticks[-2]}, "]
            out += [p for c in listed(clauses) for p in (c if isinstance(c, list) else [c])] + ["."]
    return out


def _shorter(names: list, most: int = 4) -> list:
    """The first few, and how many others there are."""
    return names if len(names) <= most else [*names[: most - 1], f"{len(names) - most + 1} others"]


def _trend_page(seen: dict, ticks: list, called: Names) -> dict:
    """The page of one check. ``seen`` maps the number of a run to the check's result in it."""
    when = max(seen)
    last, is_news = seen[when], _step(seen, len(ticks) - 1) > 0
    judged: dict = {}
    for c in last["conditions"]:
        judged.setdefault(c["metric"], []).append(as_condition(c))
    names = dict.fromkeys(k for c in seen.values() for k in c["metrics"])
    charts = {
        k: _chart(k, seen, last["labels"].get(k), judged.get(k), ticks, called) for k in names
    }
    ordered = sorted(charts, key=lambda k: k not in judged)  # judged metrics first
    if when < len(ticks) - 1:  # its charts stay, and what it said then is no result of today
        said = f"Not in the latest run. On {ticks[when]}: {last['summary']}"
        last = {**last, "status": SKIP, "summary": said, "metrics": {}, "conditions": []}
    latest = CheckResult(
        last["id"],
        last["name"],
        last["group"],
        last["status"],
        metrics=last["metrics"],
        conditions=[as_condition(c) for c in last["conditions"]],
    )
    limits = gauges(latest)
    runs = {
        "type": "runs",
        "title": "Result of each run",
        "statuses": [seen[i]["status"] if i in seen else None for i in range(len(ticks))],
        "labels": ticks,
    }
    metrics = {k: v for k, v in last["metrics"].items() if k in last["labels"] and "." not in k}
    return {
        "id": last["key"],
        "name": last["name"],
        "aka": "",
        "group": last["group"],
        "status": last["status"],
        "question": "",
        "why": called(reason(last["id"])) if last["status"] in (FAIL, WARN) else "",
        "advice": "",
        "summary": last["summary"],
        "tag": f"since {ticks[-1]}" if is_news else "",
        "fix": "",
        "accept": "",
        "related": [],
        "detail": "",
        "gauges": limits,
        "figures": figures(last["id"], last["metrics"], last["labels"], limits, called),
        "weight": last.get("weight", 5),
        "metrics": [
            [last["labels"][k][0], fmt_value(v, last["labels"][k][1])] for k, v in metrics.items()
        ],
        "blocks": [runs, *(charts[k] for k in ordered if charts[k])],
    }


def _chart(metric: str, seen: dict, label, conditions, ticks: list, called) -> Optional[dict]:
    """One metric over all runs, with its limits shaded. None when there is nothing to draw."""
    if metric.startswith("reference_") or "." in metric and not conditions:
        return None  # one chart per column or class would be too many

    def points(name):
        values = [(i, c["metrics"].get(name)) for i, c in sorted(seen.items())]
        return [[i, v] for i, v in values if isinstance(v, (int, float))]

    now, ref = points(metric), points(f"reference_{metric}")
    if label is None or not now:
        return None
    if not conditions and all(v == QUIET.get(metric) for _, v in now):
        return None  # nothing was ever left out, or found
    if counts_rows(metric) and not conditions:
        return None  # each run says it in words, and ``MissingPredictions`` has the charts
    series = [{"name": called.of("current"), "role": "current", "points": now}]
    if ref:
        series.append({"name": called.of("reference"), "role": "reference", "points": ref})
    chart = B.line(label[0], series, y_fmt=label[1], x_labels=ticks)
    if conditions:
        limits = [x for c in conditions for x in (c.low, c.high) if x is not None]
        marks = [*(y for _, y in now), *(y for _, y in ref), *limits]
        room = (max(marks) - min(marks)) or 1.0
        bands = zones(conditions, min(marks) - room, max(marks) + room)
        chart["bands"] = [z for z in bands if z["status"] != PASS]
    return chart

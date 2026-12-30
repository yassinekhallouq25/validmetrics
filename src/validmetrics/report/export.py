"""A report as plain data, for files and other programs, and how to read it again."""

from __future__ import annotations

import re
from datetime import datetime, timezone

from ..core import ConditionResult
from ..core.status import ERROR, ORDER
from ..display.blocks import clean
from ..version import __version__
from ..wording import numbered

SCHEMA = 1  # goes up when a part changes its meaning or is no longer there. New parts may come


def as_data(report) -> dict:
    """A report without charts, and without rows of the data. Holds nothing that JSON can't."""
    checks = [
        {
            "id": r.id,
            "key": r.key,
            "name": r.name,
            "group": r.group,
            "status": r.status,
            "original_status": r.original_status,
            "summary": r.summary,
            "weak": r.weak,
            "metrics": r.metrics,
            "labels": {k: list(label) for k, label in r.labels.items()},
            "conditions": [vars(c) for c in r.conditions],
            "weight": r.weight,
            "certain": r.certain,
            "lacks": r.lacks,
            "seconds": r.seconds,
        }
        for r in report.results
    ]
    return clean(
        {
            "schema_version": SCHEMA,
            "version": __version__,
            "name": report.name,
            "created": report.created.isoformat(),
            "status": report.status,
            "counts": report.counts,
            "meta": report.meta,
            "checks": checks,
        }
    )


# What the pages need of each check in a stored run.
NEEDED = {
    **{part: str for part in ("id", "name", "group", "status", "summary")},
    **{"metrics": dict, "labels": dict, "conditions": list},
}


def as_run(run: dict) -> dict:
    """A stored run with all that the pages need. Raises an error when something isn't there."""
    if run.get("schema_version", 0) > SCHEMA:
        raise ValueError(
            f"written by validmetrics {run.get('version')}, which is newer than this one"
        )
    when = datetime.fromisoformat(run["at"])
    when = when if when.tzinfo else when.replace(tzinfo=timezone.utc)
    if "created" in run:  # which tells the later one of two runs for the same date
        datetime.fromisoformat(run["created"])
    for part in ("meta", "tags"):
        if not isinstance(run.get(part) or {}, dict):
            raise TypeError(f"{part} is no dict")
    for c in run["checks"]:
        for part, kind in NEEDED.items():
            if not isinstance(c[part], kind):
                raise TypeError(f"{part} is no {kind.__name__}")
        if c["status"] not in ORDER:
            raise ValueError(f"{c['status']!r} is no status")
        if any(len(label) != 2 for label in c["labels"].values()):
            raise ValueError("a label comes with its format")
        for stored in c["conditions"]:
            as_condition(stored)
    # Before 0.10.1 there were no keys, and a check that came twice had the same name twice.
    keys = numbered([c.get("key") or c["id"] for c in run["checks"]])
    names = numbered([c["name"] for c in run["checks"]])
    checks = [
        {**c, "key": k, "name": n, "lacks": _lacks(c)}
        for c, k, n in zip(run["checks"], keys, names)
    ]
    # To compare, and to show: midnight in Paris is still the day before in UTC.
    times = {"at": when.astimezone(timezone.utc).isoformat(), "local": when.isoformat()}
    return {**run, **times, "name": str(run["name"]), "checks": checks}


def tags_of(run: dict) -> str:
    """What sets a stored run apart from others of the same date, such as 'model=v1, region=EU'."""
    return ", ".join(f"{k}={v}" for k, v in sorted((run.get("tags") or {}).items()))


def _lacks(stored: dict) -> str:
    """What an error was about (see ``CheckResult``). Before 0.14.3, only its text told."""
    if "lacks" in stored or stored["status"] != ERROR:
        return stored.get("lacks", "")
    if re.search(r"predict(_proba)? failed on ", stored["summary"]):
        return "answers"
    return "column" if re.search(r"olumns? not found|has no column", stored["summary"]) else ""


def as_condition(stored: dict) -> ConditionResult:
    known = {k: v for k, v in stored.items() if k in ConditionResult.__dataclass_fields__}
    return ConditionResult(**known)

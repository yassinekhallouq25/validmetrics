"""What needs someone now, and what can wait for the next batch.

With a dozen checks on every batch, one of them fails by chance now and then. So most alerts wait
until a check has failed several times in a row. A batch that is empty or lacks a column is no
matter of chance, and doesn't wait.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import List

from ..core import ERROR, FAIL, INFO, SKIP

BAD = (FAIL, ERROR)


@dataclass(frozen=True)
class Alert:
    """A check that needs someone.

    key:    the check, as in ``report[key]``
    runs:   how many times in a row it has failed
    since:  the date of the first of them
    is_new: False when the run before said the same
    """

    key: str
    name: str
    summary: str
    weight: int
    runs: int
    since: datetime
    is_new: bool = True

    def __str__(self) -> str:
        again = "" if self.runs == 1 else f" ({self.runs} times in a row, since {_day(self.since)})"
        return f"{self.name}{again}: {self.summary}"


def active(runs: List[dict], after: int = 2) -> List[Alert]:
    """The alerts at the latest of these runs, the most serious first.

    runs:  what ``History.runs`` returns for one suite, the oldest first
    after: how many times in a row a check has to fail. Those that are ``certain`` don't wait
    """
    if not runs:
        return []
    before = {a.key for a in _at(runs[:-1], after)}
    found = [Alert(**{**vars(a), "is_new": a.key not in before}) for a in _at(runs, after)]
    return sorted(found, key=lambda a: (-a.weight, -a.runs, a.name))


def cleared(runs: List[dict], after: int = 2) -> List[str]:
    """The names of the checks that had an alert in the run before, and are fine now."""
    if len(runs) < 2:
        return []
    fine = {c["key"] for c in runs[-1]["checks"] if c["status"] not in (*BAD, SKIP, INFO)}
    return [a.name for a in _at(runs[:-1], after) if a.key in fine]


def _at(runs: List[dict], after: int) -> List[Alert]:
    out: List[Alert] = []
    checks = runs[-1]["checks"] if runs else []
    # Without a column, or without rows, other checks can't run. That is no news of its own.
    explained = any(c["status"] == FAIL and c.get("certain") for c in checks)
    for c in checks:
        if c["status"] not in BAD or c["status"] == ERROR and explained:
            continue
        streak = _streak(runs, c["key"])
        if len(streak) >= after or c.get("certain") or c["status"] == ERROR:
            since = datetime.fromisoformat(streak[-1]["at"])
            weight = c.get("weight", 5)
            out.append(Alert(c["key"], c["name"], c["summary"], weight, len(streak), since))
    return out


def _streak(runs: List[dict], key: str) -> List[dict]:
    """The runs in a row in which a check failed, the latest first. One without a verdict, such as
    a batch whose labels were not there yet, neither counts nor ends it."""
    out = []
    for run in reversed(runs):
        status = next((c["status"] for c in run["checks"] if c["key"] == key), SKIP)
        if status in BAD:
            out.append(run)
        elif status not in (SKIP, INFO):
            break
    return out


def _day(when: datetime) -> str:
    return when.strftime("%d %b %Y")

"""What needs someone now, and what can wait for the next batch.

With a dozen checks on every batch, one of them fails by chance now and then. So most alerts wait
until a check has failed several times in a row. A batch that is empty or lacks a column is no
matter of chance, and doesn't wait. In the same way, an alert is only over when the check has been
fine several times in a row. Otherwise a value close to its limit would make news every week.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import List, Tuple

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
    """The alerts at the latest of these runs, the most serious first. A check that is fine this
    time is not among them, also when its alert is not over yet.

    runs:  what ``History.runs`` returns for one suite, the oldest first
    after: how many times in a row a check has to fail. Those that are ``certain`` don't wait
    """
    found = []
    for c, story in _stories(runs, after):
        if story.is_open and c["status"] in BAD:
            weight, since = c.get("weight", 5), datetime.fromisoformat(story.since)
            told = c["key"], c["name"], c["summary"], weight, story.failed, since
            found.append(Alert(*told, is_new=story.changed))
    return sorted(found, key=lambda a: (-a.weight, -a.runs, a.name))


def cleared(runs: List[dict], after: int = 2) -> List[str]:
    """The names of the checks whose alert is over with the latest of these runs."""
    return [c["name"] for c, story in _stories(runs, after) if story.changed and not story.is_open]


@dataclass
class _Story:
    """One check, run after run."""

    is_open: bool = False
    changed: bool = False  # with the latest run
    at_once: bool = False  # it opened without waiting, so it needn't wait to end
    failed: int = 0  # since it was last fine
    fine: int = 0  # times in a row
    since: str = ""

    def go_on(self, status: str, at: str, certain: bool, after: int):
        self.changed = False
        if status in BAD:
            if not self.failed or self.fine and not self.is_open:
                self.failed, self.since = 0, at
            self.failed, self.fine = self.failed + 1, 0
            if not self.is_open and (certain or self.failed >= after):
                self.is_open = self.changed = True
                self.at_once = certain
        elif status not in (SKIP, INFO):  # without a verdict, nothing changes
            self.fine += 1
            if self.is_open and (self.at_once or self.fine >= after):
                self.is_open, self.changed = False, True
            if not self.is_open:
                self.failed = 0


def _stories(runs: List[dict], after: int) -> List[Tuple[dict, _Story]]:
    """(its latest result, how it got there) for each check of the latest run."""
    stories: dict = {}
    for run in runs:
        # Without a column, or without rows, other checks can't run. That is no news of its own.
        explained = any(c["status"] == FAIL and c.get("certain") for c in run["checks"])
        for c in run["checks"]:
            status = SKIP if c["status"] == ERROR and explained else c["status"]
            certain = bool(c.get("certain")) or status == ERROR
            at = run.get("local", run["at"])
            stories.setdefault(c["key"], _Story()).go_on(status, at, certain, after)
        for key in stories.keys() - {c["key"] for c in run["checks"]}:
            stories[key].changed = False
    return [(c, stories[c["key"]]) for c in runs[-1]["checks"]] if runs else []


def _day(when: datetime) -> str:
    return when.strftime("%d %b %Y")

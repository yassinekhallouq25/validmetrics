"""What needs someone now, and what can wait for the next batch.

With a dozen checks on every batch, one of them fails by chance now and then. So most alerts wait
until a check has failed several times in a row. A batch that is empty or lacks a column is no
matter of chance, and doesn't wait. In the same way, an alert is only over when the check has been
fine several times in a row. Otherwise a value close to its limit would make news every week.

A check that only warns where it would fail, because of a guess, is no alert by itself. It counts as
a failure when it gets worse than it was from the start, because the guess can't explain that. And
it never ends an alert, unless it is back at the level from before.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterator, List, NamedTuple, Optional, Tuple

from ..checks import BatchSize
from ..core import ERROR, FAIL, INFO, PASS, SKIP, WARN
from ..report.levels import levels_of
from ..wording import numbered
from .decline import FromTheStart

BAD = (FAIL, ERROR)
SIZE = BatchSize.__name__
# What a broken batch keeps other checks from: {what they lack: the checks that explain it}. Any
# other error has a cause of its own.
EXPLAINED = {
    "column": ("SchemaMatch",),
    "answers": ("SchemaMatch", "NewCategories", "NewMissingValues", "OutOfRange"),
}


@dataclass(frozen=True)
class Alert:
    """A check that needs someone.

    key:    the check, as in ``report[key]``
    runs:   failures since this incident began, excluding skips and recovery attempts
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
        again = "" if self.runs == 1 else f" ({self.runs} failures since {_day(self.since)})"
        return f"{self.name}{again}: {self.summary}"


class Patience(NamedTuple):
    """How often something has to happen in a row before it is an alert."""

    after: int = 2  # failures
    escalate: Optional[int] = None  # failures that only warn, because of a guess. None: never


def active(runs: List[dict], after: int = 2, escalate: Optional[int] = None) -> List[Alert]:
    """The alerts at the latest of these runs, the most serious first. A check that is fine this
    time is not among them, also when its alert is not over yet.

    runs:  what ``History.runs`` returns for one suite, the oldest first
    after, escalate: as in ``Monitor``. Checks that are ``certain`` don't wait
    """
    return alert_state(runs, Patience(after, escalate))[0]


def alert_state(runs: List[dict], patience: Patience, watched: Optional[set] = None) -> tuple:
    """(the alerts, the names of those that are over, {check: (name, since when)} of all that are
    open), at the latest of these runs.

    watched: the checks that are still in the suite. Nobody can tell about any other
    """
    last = deque(_stories(runs, patience), maxlen=1)
    return _state(last[0] if last else [], watched)


def alert_states(
    runs: List[dict], patience: Patience, watched: Optional[set] = None
) -> Iterator[tuple]:
    """What ``alert_state`` says, for each of these runs."""
    for told in _stories(runs, patience):
        yield _state(told, watched)


def _state(told: List[tuple], watched: Optional[set]) -> tuple:
    found, closed, opened = [], [], {}
    for c, story in told:
        if watched is not None and not is_watched(c["key"], watched):
            continue
        if story.is_open:
            opened[c["key"]] = (c["name"], story.since)
        elif story.changed:
            closed.append(c["name"])
        if story.is_open and story.fails:
            weight, since = c.get("weight", 5), datetime.fromisoformat(story.since)
            summary = " ".join(filter(None, [c.get("summary", ""), story.why]))
            told = c["key"], c["name"], summary, weight, story.failed, since
            found.append(Alert(*told, is_new=story.changed))
    return sorted(found, key=lambda a: (-a.weight, -a.runs, a.name)), closed, opened


def cleared(runs: List[dict], after: int = 2, escalate: Optional[int] = None) -> List[str]:
    """The names of the checks whose alert is over with the latest of these runs."""
    return alert_state(runs, Patience(after, escalate))[1]


@dataclass
class _Story:
    """One check, run after run."""

    is_open: bool = False
    changed: bool = False  # with the latest run
    at_once: bool = False  # it opened without waiting, so it needn't wait to end
    failed: int = 0  # since it was last fine
    fine: int = 0  # times in a row
    since: str = ""
    fails: bool = False  # with the latest run, also when that one only warns
    why: str = ""  # it does although it only warns
    broken: List[str] = field(default_factory=list)  # runs in a row beyond the usual limit
    start: FromTheStart = field(default_factory=FromTheStart)

    def go_on(self, c: dict, at: str, patience: Patience):
        """c: what the check found in the next run"""
        self.changed, self.fails, self.why, status = False, c["status"] in BAD, "", c["status"]
        if status in (SKIP, INFO):  # without a verdict, nothing changes
            return
        softened, known, overdue = is_softened(c), True, False
        self.broken = [*self.broken, at] if self.fails or softened else []
        if softened:
            worse = self.start.decline(levels_of(c))
            overdue = patience.escalate is not None and len(self.broken) >= patience.escalate
            if overdue:
                worse = f"It is beyond its usual limit in {len(self.broken)} batches in a row."
            self.why, self.fails, known = worse or "", bool(worse), worse is not None
        if self.fails:
            self._fail(at, bool(c.get("certain")) or status == ERROR, patience.after, overdue)
        elif known or not self.is_open:
            self._hold(patience.after)
            if not self.is_open:
                self.start.learn(levels_of(c))
        else:  # it is beyond its usual limit again, so what was fine before it was no recovery
            self.fine = 0

    def _fail(self, at: str, certain: bool, after: int, overdue: bool):
        if not self.failed or self.fine and not self.is_open:
            self.failed, self.since = 0, at
        self.failed, self.fine = self.failed + 1, 0
        if overdue and not self.is_open:  # the runs before this one count as well now
            self.failed, self.since = len(self.broken), self.broken[0]
        if not self.is_open and (certain or overdue or self.failed >= after):
            self.is_open = self.changed = True
            self.at_once = certain

    def _hold(self, after: int):
        self.fine += 1
        if self.is_open and (self.at_once or self.fine >= after):
            self.is_open, self.changed = False, True
        if not self.is_open:
            self.failed = 0


def is_softened(check: dict) -> bool:
    """Whether a stored check only warns where its usual limit would fail."""
    return check["status"] == WARN and check.get("original_status") == FAIL


def size_key(keys: list) -> str:
    """Reserve a free report key even when a user named another check BatchSize."""
    return numbered([*keys, SIZE])[-1]


def _with_size(run: dict) -> list:
    """The results of a run, and whether there were rows at all when no check of the suite looks at
    the size. An empty batch is judged by that alone, and the next one with rows ends the alert."""
    rows = (run.get("meta") or {}).get("current_rows")
    if rows is None or any(c.get("id") == SIZE for c in run["checks"]):
        return run["checks"]
    key = run["meta"].get("size_key") or size_key([c["key"] for c in run["checks"]])
    size = {"id": SIZE, "key": key, "name": BatchSize.name, "certain": True}
    return [*run["checks"], {**size, "status": PASS if rows else FAIL}]


def _stories(runs: List[dict], patience: Patience) -> Iterator[List[Tuple[dict, _Story]]]:
    """After each run: (its latest result, how it got there) for each check so far. The next run
    changes the stories."""
    stories: dict = {}
    latest = {}
    for run in runs:
        checks = _with_size(run)
        broken = {c.get("id", "") for c in checks if c["status"] == FAIL and c.get("certain")}
        for key in latest:
            latest[key] = {**latest[key], "status": SKIP}
        for c in checks:
            status = SKIP if c["status"] == ERROR and _explained(c, broken) else c["status"]
            latest[c["key"]] = {**c, "status": status}
            at = run.get("local", run["at"])
            stories.setdefault(c["key"], _Story()).go_on(latest[c["key"]], at, patience)
        for key in stories.keys() - {c["key"] for c in checks}:
            stories[key].changed = stories[key].fails = False
        yield [(c, stories[c["key"]]) for c in latest.values()]


def _explained(check: dict, broken: set) -> bool:
    """Whether an error is no news of its own, because of what is broken in the same batch.

    broken: the ids of the checks that failed, and not by chance
    """
    kinds = {name.partition(".")[0] for name in broken}  # NewCategories.by.region is one as well
    return not kinds.isdisjoint(EXPLAINED.get(check.get("lacks"), ()))


def is_watched(key: str, watched: set) -> bool:
    """Whether this check of a report is one of these. When a suite has two with the same name, the
    report calls the second one 'Outliers (2)'. That can also be a name of yours."""
    return key in watched or re.sub(r" \(\d+\)$", "", key) in watched


def _day(when: datetime) -> str:
    return when.strftime("%d %b %Y")

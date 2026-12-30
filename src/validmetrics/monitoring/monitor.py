"""One batch after the other, against the same reference."""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, List, Optional

import pandas as pd

from ..calc.dates import DAY, batch_dates, length_of_time, read_alike, utc, written
from ..checks import BatchDates, BatchSize, FeatureDrift
from ..core import FAIL
from ..data import Dataset
from ..report import History, Report
from ..report.export import as_run
from ..snippets import source
from ..suites import Suite, monitoring_suite
from ..wording import numbered, plural, some
from .alerts import SIZE, Alert, Patience, alert_state, size_key
from .reference import Reference
from .usual import moving, settings_of, spans_enough

REMEMBERED = 20  # earlier batches, to know the usual size
LATE = 1.5  # periods without a new batch


class Monitor:
    """Watches a model in production.

    monitor = vm.Monitor(train, model=model, history="runs", every="7D")
    result = monitor.check(this_week)
    result.report    # what a suite returns
    result.alerts    # what needs someone now
    monitor.overdue()  # a sentence when the next batch should be here by now
    """

    def __init__(
        self,
        reference,
        model: Any = None,
        history="runs",
        *,
        every: Optional[str] = None,
        after: int = 2,
        escalate: Optional[int] = None,
        suite: Optional[Suite] = None,
        positive=None,
        threshold: Optional[float] = None,
        examples: bool = True,
    ):
        """reference: a ``Reference``, the file of a saved one, or the training data
        model:     the model. Not needed when the batches hold its predictions
        history:   where to keep the results: a folder, or a ``History``
        every:     how often a batch comes, such as "7D" or "12h"
        after:     consecutive failing verdicts needed to open an alert (skips pause)
        escalate:  a check that fails by its usual limit and only warns, because of a guess, opens
                   an alert after so many times in a row. None: only when it gets worse
        suite:     the checks (default: ``monitoring_suite()``)
        positive, threshold, examples: as in ``Suite.run``. A ``Reference`` has the first two
        """
        self.suite = monitoring_suite() if suite is None else suite
        if isinstance(reference, (pd.DataFrame, Dataset)):
            settings = dict(positive=positive, threshold=threshold, suite=self.suite)
            reference = Reference(reference, model, every=every, rows=None, **settings)
        elif not isinstance(reference, Reference):
            reference = Reference.load(reference)
        if after < 1:
            raise ValueError("after must be 1 or more")
        if escalate is not None and escalate < 1:
            raise ValueError("escalate must be 1 or more, or None")
        self.reference, self.model = reference, model
        self.after, self.escalate = after, escalate
        self.history = history if isinstance(history, History) else History(history)
        self.every = None if every is None else length_of_time(every)
        advice = self._advice(every, suite)
        if advice:
            warnings.warn(advice, stacklevel=2)
        self.positive = reference.positive if positive is None else positive
        self.threshold = reference.threshold if threshold is None else threshold
        self.examples = examples

    def check(self, batch, at=None, about: Optional[dict] = None) -> Watched:
        """Judge a batch, keep the result, and say what needs someone.

        batch: a table with the same columns as the reference, or a ``Dataset``
        at:    the date the batch is for (default: its newest date, or now). Checking a batch for
               the same date again takes the place of the first time
        about: what to remember about this run, such as the version of the model
        """
        with self.history.exclusive():
            return self._check(batch, at, about)

    def _check(self, batch, at, about):
        if isinstance(batch, pd.DataFrame) and batch.empty:
            now = self.reference.dataset.with_df(self.reference.dataset.df.iloc[:0])
        else:
            now = self.reference.like(batch)
        newest = _newest(now, self.reference.dataset, at, self.every)
        when = utc(at) if at is not None else newest or utc(datetime.now().astimezone())
        when = when.replace(nanosecond=0)  # Python knows nothing smaller than a microsecond
        known = [(utc(r["at"]), r) for r in self.history.monitoring_runs(self.suite.name)]
        runs, end = [r for date, r in known if date < when], last_possible(self.every)
        # A slip in the date of one batch, such as 2062, must not make all others late.
        later = [r for date, r in known if date > when and (date <= end or when > end)]
        suite = self._for(runs, at)
        sized = [c for c in suite.checks if isinstance(c, BatchSize)]
        automatic = None if sized else size_key([c.key for c in suite.checks])
        if len(now):
            report = suite.run(
                now,
                self.reference.dataset,
                self.model,
                positive=self.positive,
                threshold=self.threshold,
                examples=self.examples,
                about=about,
            )
        else:  # nothing in it to compare, and one thing to say
            if automatic:
                size = BatchSize()
                size._key = automatic
                sized.append(size)
            report = Suite(suite.name, sized).run(now, about=about)
            if automatic:
                report.results[0].accept = 'suite += vm.BatchSize().expect("rows", vm.gte(0))'
        # A check may be inapplicable and absent from the report. Remember which
        # key was reserved so replay still closes the right empty-batch alert.
        if automatic and automatic != SIZE:
            report.meta["size_key"] = automatic
        # For the dashboard, which has nothing but the stored results.
        report.meta["monitor"] = {
            "every": None if self.every is None else self.every.total_seconds(),
            "after": self.after,
            "escalate": self.escalate,
            "watched": sorted(self._watched),
        }
        report.meta["newest"] = newest.isoformat() if newest is not None else None
        self.history.add(report, at=when.to_pydatetime())
        runs = [*runs, as_run({**report.to_dict(), "at": when.isoformat()})]
        patience = Patience(self.after, self.escalate)
        alerts, cleared, unresolved = alert_state(runs, patience, self._watched)
        if later:  # what is open is up to the latest batch, and not up to one that came late
            runs += later
            cleared, unresolved = [], alert_state(runs, patience, self._watched)[2]
        state = alerts, cleared, unresolved, bool(later)
        return Watched(report, *state, self.history.store, self._watched)

    def overdue(self, now=None) -> str:
        """A sentence when the next batch should be here by now, and empty when all is well. Run
        it on a schedule of its own: a batch that never comes can't report itself."""
        if self.every is None:
            raise ValueError('Say how often a batch comes, such as Monitor(..., every="7D")')
        return overdue(self.history, self.every, now, self.suite.name)

    def save_html(self, path) -> str:
        """The page with all batches over time."""
        return self.history.save_html(path, self.suite.name)

    @property
    def _watched(self) -> set:
        """The names of the checks that can raise an alert. That a batch is empty is one for any
        suite, because no other check has something to say about it."""
        sized = any(isinstance(c, BatchSize) for c in self.suite.checks)
        keys = numbered([c.key for c in self.suite.checks])
        return set(keys) if sized else {*keys, size_key(keys)}

    def _advice(self, every, suite) -> str:
        """What to say when the reference could know better how much a normal batch differs."""
        known, learned = self.reference.usual, self.reference.learned
        if not known and not (self.every and spans_enough(self.reference.dataset, self.every)):
            return ""
        checks = moving(self.suite.checks)
        others = [c.name for key, c in checks.items() if learned.get(key) != settings_of(c)]
        if not others:
            return ""
        where = f" in {some(others)}" if known else ""
        again = f"every={source(every) if every else '...'}{', suite=suite' if suite else ''}"
        return (
            f"This reference doesn't know how much a normal batch differs{where}, so there can be "
            f"more alerts than needed. Make it again with Reference(data, model, {again})"
        )

    # ---- what is known from earlier batches ----

    def _for(self, runs: List[dict], at) -> Suite:
        """The suite, with what its checks need to know about earlier batches."""
        suite = Suite(self.suite.name, [copy.copy(c) for c in self.suite.checks])
        keys = numbered([c.key for c in suite.checks])
        for c, key in zip(suite.checks, keys):
            c.usual = self.reference.usual_for(c)
            c._key = key  # stable even when only size checks run on an empty batch
            if isinstance(c, BatchSize) and not c.earlier:
                c.earlier = _sizes(runs)
            elif isinstance(c, BatchDates):
                c.previous = c.previous or _last_date(runs)
                c.every, c.at = c.every or self.every, at
            elif isinstance(c, FeatureDrift) and not c.importance:
                c.importance = self.reference.importance
        return suite


@dataclass
class Watched:
    """What ``Monitor.check`` found.

    report:  every check, as from ``Suite.run``
    alerts:  what needs someone now, the most serious first
    cleared: the names of checks whose alert is over: they are fine again, or back at the level from
             before it
    unresolved: {check: (its name, since when)} for all alerts that are open, also when the check
             was skipped this time or was fine only once
    late:    whether a batch for a later date was checked before this one. Then ``unresolved`` is
             what is open since that later one, and ``alerts`` are about this one only
    """

    report: Report
    alerts: List[Alert] = field(default_factory=list)
    cleared: List[str] = field(default_factory=list)
    unresolved: dict = field(default_factory=dict)
    late: bool = False
    _store: Any = field(default=None, repr=False)
    _watched: set = field(default_factory=set, repr=False)  # see ``Monitor``

    @property
    def pending(self) -> List[str]:
        """Open alerts without a fresh failure, including skipped checks."""
        active_keys = {a.key for a in self.alerts}
        return [v[0] for k, v in self.unresolved.items() if k not in active_keys]

    @property
    def softened(self) -> List[str]:
        """The checks that fail by their usual limit and only warn, because of a guess such as that
        the model knows the reference by heart. One that got worse since the first batches is among
        the alerts instead."""
        alerts = {a.key for a in self.alerts}
        return [r.name for r in self.report.results if r.original_status and r.key not in alerts]

    @property
    def is_news(self) -> bool:
        """Whether something changed since the batch before, so that a message says something."""
        return not self.late and (bool(self.cleared) or any(a.is_new for a in self.alerts))

    def message(self, link: str = "") -> str:
        """The alerts as a short text, for a chat or an email."""
        said = "nothing failed this time" if self.pending else "no alerts"
        said = plural(len(self.alerts), "alert") if self.alerts else said
        lines = [f"{self.report.name}: {said}"]
        lines += [f"{k}: {v}" for k, v in self.report.about.items()]
        if self.late:
            lines.append("This batch came late. One for a later date was checked before.")
        lines += [f"- {'' if a.is_new else 'Still: '}{a}" for a in self.alerts]
        if self.pending:
            lines.append(f"Still unresolved: {some(self.pending)}")
        softened = self.softened
        fine = [name for name in self.cleared if name not in softened]
        lines += [f"Fine again: {some(fine)}"] if fine else []
        back = [name for name in self.cleared if name in softened]
        lines += [f"Back to how it was before the alert: {some(back)}"] if back else []
        if softened:
            lines.append(f"Fails by its usual limit, and only warns: {some(softened)}")
        return "\n".join([*lines, *([link] if link else [])])

    def raise_if_alert(self, *, include_pending: bool = False) -> Watched:
        """Stop on current alerts, optionally also during recovery or skipped checks."""
        if self.alerts or (include_pending and self.pending):
            raise AlertRaised(self.message())
        return self

    def __repr__(self) -> str:
        return self.message()


class AlertRaised(AssertionError):
    """Raised by ``Watched.raise_if_alert``."""


def overdue(history: History, every, now=None, name: Optional[str] = None) -> str:
    """See ``Monitor.overdue``."""
    return overdue_among(history.latest(name, strict=True), length_of_time(every), now)


def overdue_among(runs: List[dict], every: pd.Timedelta, now=None) -> str:
    """See ``Monitor.overdue``. ``runs`` are those of one model."""
    now = utc(now or datetime.now(timezone.utc))
    came = [_came(run, every) for run in runs]
    came = [(when, how) for when, how in came if when <= last_possible(every, now)]
    if not came:
        return "No batch has come yet."
    last, how = max(came)
    if (now - last) <= LATE * every:
        return ""
    due = written(last + every, every)
    return f"The last batch {how} {written(last, every)}. The next one was due on {due}."


def _came(run: dict, every) -> tuple:
    """(when a batch came, how to say it): the date it is for, or the time it was checked when that
    date is further ahead than one period. It was a slip then, it has another time zone, or the
    batch predicts a time to come. None of these says that the next batch can take longer."""
    date = utc(run["local"])
    checked = datetime.fromisoformat(run["created"]) if run.get("created") else date
    if date <= checked + every:
        return date, "is for"
    return utc(checked.astimezone()), "came on"


def last_possible(every, now=None) -> pd.Timestamp:
    """The latest date that a batch can be for today: the end of a period that begins now, and one
    day more because clocks and time zones differ."""
    now = utc(now or datetime.now(timezone.utc))
    return now + (every or pd.Timedelta(0)) + DAY


def _newest(ds: Dataset, reference: Dataset, at, every) -> Optional[pd.Timestamp]:
    """The newest date in a batch. One in the future is a slip, and doesn't count."""
    if ds.datetime is None or not len(ds):
        return None
    dates = ds.df[ds.datetime]
    if reference.datetime is not None:  # which can tell whether 04/01/2024 is in April
        same, _ = read_alike(dates, reference.df[reference.datetime])
        dates = dates if same is None else same
    newest, _ = batch_dates(dates, at, every, history=True)
    return newest if pd.notna(newest) else None


def _sizes(runs: List[dict]) -> List[int]:
    """How many rows the last batches had, without those whose size was a problem."""
    sizes = []
    for r in runs:
        status = {c["id"]: c["status"] for c in r["checks"]}.get("BatchSize")
        rows = (r.get("meta") or {}).get("current_rows")
        if rows and status != FAIL:
            sizes.append(rows)
    return sizes[-REMEMBERED:]


def _last_date(runs: List[dict]):
    """The newest date so far. An old file that was sent again doesn't turn it back."""
    dates = [(r.get("meta") or {}).get("newest") for r in runs]
    return max((d for d in dates if d), key=utc, default=None)

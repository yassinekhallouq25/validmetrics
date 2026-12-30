"""The base of all checks, and how one runs."""

from __future__ import annotations

import time
import traceback
from dataclasses import replace
from typing import Any, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..data import Context, Dataset
from ..display.examples import Rows, as_table, take, without_examples
from ..errors import NotApplicable, Unavailable
from ..snippets import source
from ..wording import capital, some
from .inputs import look_for
from .limits import (
    Condition,
    ConditionResult,
    Op,
    finite_or_none,
    judge,
    lte,
    moved_limits,
    or_usual,
    verdict,
    why_weak,
    with_room,
)
from .results import CheckResult, Measured, Shown
from .status import ERROR, FAIL, INFO, NOT_APPLICABLE, PASS, SKIP, WARN


def unpacked(names: Sequence) -> tuple:
    """Those of ``f("a", "b")``, also when they came as one list: ``f(["a", "b"])``."""
    in_a_list = len(names) == 1 and isinstance(names[0], (list, set, pd.Index))
    return tuple(names[0] if in_a_list else names)


def as_check(c: Any) -> Check:
    """The same one, or an error for a class or a name in its place."""
    if isinstance(c, Check):
        return c
    raise TypeError(f"{c!r} is not a check. Did you forget the parentheses?")


class Check:
    """Base class. A subclass sets the texts below and has up to three methods.

    ``measure`` turns the data into numbers, ``default_conditions`` sets limits on them, and
    ``show`` puts them in words and charts. The last two only get what was measured.
    """

    name = ""
    aka = ""  # other names for it, which the search of a report knows too
    group = "Custom"
    weight = 5  # how early the summary mentions a problem, 1 to 10
    question = ""
    advice = ""
    requires: Sequence[str] = ()
    labels: dict = {}  # metric: (readable label, format)
    finds_rows = False  # whether it can say which rows are behind what it found
    compares = True  # False when it is about one dataset, so that it never sees a reference
    certain = False  # True when a failure is never chance, so that an alert needn't wait
    goal: tuple = ()  # (metric, lte or gte): how good is good enough, which only you can say

    def __new__(cls, *_, **__):
        # Not in __init__, because a check of your own can forget to call that one.
        self = super().__new__(cls)
        self._custom: List[Condition] = []
        self._use_defaults = True
        self._only: tuple = ()
        self._ignored: tuple = ()
        self._required = False
        self._key = ""
        self.usual: dict = {}  # {metric: (low, high)}, how far normal data goes. See ``Reference``
        return self

    def __init__(self):
        """Settings of a check go here, and stay there as attributes."""

    @property
    def id(self) -> str:
        return type(self).__name__

    @property
    def key(self) -> str:
        """The name that you gave it, or its id."""
        return self._key or self.id

    # ---- the three steps ----

    def measure(self, ctx: Context) -> Measured:
        """The numbers. No other step sees the data or the model."""
        raise NotImplementedError(f"{type(self).__name__} needs a measure() method")

    def default_conditions(self, found: Measured) -> List[Condition]:
        """The limits that hold unless ``expect`` replaces them."""
        return []

    def show(self, found: Measured) -> Shown:
        """What to say about the numbers, and what to draw."""
        return Shown()

    def is_certain(self, found: Measured) -> bool:
        """Whether this failure can't be chance, for a check that has to look closer."""
        return self.certain

    # ---- your settings ----

    def expect(self, metric: str, op: Op, severity: str = FAIL) -> Check:
        """Add a condition. It replaces the default conditions on that metric."""
        if severity not in (FAIL, WARN):
            raise ValueError("severity must be 'fail' or 'warn'")
        if not isinstance(op, Op):
            raise TypeError("Pass a comparison such as validmetrics.lt(0.3)")
        # A new list, because a copy of this check may share the old one.
        self._custom = [*self._custom, Condition(metric, op, severity)]
        return self

    def without_defaults(self) -> Check:
        """Judge by your limits alone. That goes for a check on a model too, which otherwise warns
        when only a part of the rows is behind a score."""
        self._use_defaults = False
        return self

    def only(self, *columns) -> Check:
        """Look at these features and no others. The model still gets all of them."""
        self._only = unpacked(columns)
        return self

    def ignore(self, *columns) -> Check:
        """Leave these features out of this check. The model still gets them."""
        self._ignored = unpacked(columns)
        return self

    def require(self) -> Check:
        """This check has to give a verdict. It fails when it is skipped, or has no limit to judge
        by. Without this, a check that can't run stops nothing."""
        self._required = True
        return self

    def named(self, name: str) -> Check:
        """Give this check a name of its own, to use the same one twice:
        ``vm.FeatureDrift().only("price").named("Price drift")``. The report shows it, and
        ``suite["Price drift"]`` and ``report["Price drift"]`` find it."""
        self.aka = f"{self.name}, {self.aka}"  # a search still knows the usual one
        self.name = self._key = name
        return self

    def _looks_at(self, column) -> bool:
        """For a column that is no feature: whether ``only`` and ``ignore`` leave it in."""
        return column not in self._ignored and (not self._only or column in self._only)

    def label_of(self, metric: str) -> tuple:
        """Readable label and number format.

        'recall.yes' and 'reference_recall' build on 'recall'.
        """
        if metric in self.labels:
            return self.labels[metric]
        if metric == "coverage":  # see ``Coverage``
            return "Coverage", "pct"
        if metric.startswith("noise."):
            label, fmt = self.label_of(metric[len("noise.") :])
            return f"{label}, standard error", fmt
        if metric.startswith("chance."):
            label, fmt = self.label_of(metric[len("chance.") :])
            return f"{label}, at most by chance", fmt
        if metric.startswith("reference_"):
            label, fmt = self.label_of(metric[len("reference_") :])
            return f"{label}, reference", fmt  # see ``Names``
        if "." in metric:
            for base, rest in (metric.split(".", 1), reversed(metric.rsplit(".", 1))):
                if base in self.labels:
                    return f"{self.labels[base][0]}: {rest}", self.labels[base][1]
        return metric.replace("_", " ").capitalize(), "num"

    # ---- running it ----

    def run(
        self,
        current: Dataset,
        reference: Optional[Dataset] = None,
        model: Any = None,
        *,
        seed: int = 0,
        positive=None,
        threshold: Optional[float] = None,
        examples: bool = True,
    ) -> CheckResult:
        """Run this check alone. The settings are those of ``Suite.run``."""
        settings = (seed, positive, threshold, examples)
        res = self.evaluate(Context.of(current, reference, model, *settings))
        res._name_in_code("check", "result")
        return res

    def evaluate(self, ctx: Context) -> CheckResult:
        res = CheckResult(
            self.id,
            self.name or self.id,
            self.group,
            INFO,
            self.question,
            self.advice,
            weight=self.weight,
            aka=self.aka,
            key=self.key,
            certain=self.certain,
        )
        start = time.perf_counter()
        try:
            if not self.compares:
                ctx = ctx.alone()
            if self._only or self._ignored:
                ctx = ctx.narrowed(self._only, self._ignored)
            look_for(self.requires, ctx)
            # The spread of values up to 1.8e308 is infinite, and their average can be unknown.
            with np.errstate(over="ignore", invalid="ignore"):
                self._fill_in(res, ctx)
        except NotApplicable as e:
            res.status, res.summary = NOT_APPLICABLE, str(e)
        except Unavailable as e:
            res.status, res.summary = SKIP, capital(str(e))
        except Exception as e:  # one broken check must not lose the rest of the report
            message = str(e.args[0] if isinstance(e, KeyError) and e.args else e)
            res.status, res.summary = ERROR, f"{type(e).__name__}: {' '.join(message.split())}"
            res.detail, res.lacks = traceback.format_exc(), getattr(e, "lacks", "")
        if self._required:
            self._insist(res)
        res._use_names(ctx.names)
        res.seconds = time.perf_counter() - start
        return res

    def _fill_in(self, res: CheckResult, ctx: Context):
        """Measure, judge and show."""
        found = self.measure(ctx)
        found.names = ctx.names
        res.metrics = {name: finite_or_none(v) for name, v in found.metrics.items()}
        res.data = found.data
        res.certain = self.is_certain(found)
        res.labels = {m: self.label_of(m) for m in found.metrics}

        judged = self._judge(found)
        res.conditions = [r for _, r in judged]
        res.status = verdict(res.conditions)
        gave_way = [c.softened for c in res.conditions if c.softened and c.status == WARN]
        res.original_status = FAIL if gave_way and res.status != FAIL else ""
        only_you_know = res.status == INFO and self.goal
        res.accept = self._first_limit(found.metrics) if only_you_know else self._accept(judged)

        shown, covered = self.show(found), found.coverage
        # What a check says about the label or the date has no page of a feature to go to.
        features = {str(c) for ds in ctx.sides.values() for c in ds.features}
        res.features = {c: notes for c, notes in shown.notes.items() if c in features}
        res.fix = shown.fix
        res.blocks, res.rows = self._with_rows(ctx, found, shown)
        said = [shown.summary]
        if covered is not None:
            res.left_out = {str(name): why for name, why in covered.left_out.items()}
            res.blocks += covered.blocks(ctx.names)
            said.append(covered.said)
        if res.status == PASS:
            res.weak = found.weak or why_weak(res.conditions, found.basis)
        if res.original_status:
            why = " and ".join(dict.fromkeys(gave_way))
            said.append(f"By its usual limit this fails. It only warns, because {why}.")
        said += [res.weak, *self._chosen(), *_untested(res.conditions)]
        res.summary = " ".join(filter(None, said))

    @staticmethod
    def _insist(res: CheckResult):
        """Turn a result without a verdict into a failure."""
        if res.status in (SKIP, NOT_APPLICABLE):
            res.summary = f"You require this check, and it was skipped: {res.summary}."
            res.status, res.advice = FAIL, "Pass what it needs, or don't require it."
        elif res.status == INFO:
            res.summary += " You require a verdict, and there is no limit to judge this by."
            res.status, res.advice = FAIL, "Set a limit with expect(), or don't require it."
        elif any(c.status == SKIP for c in res.conditions):
            res.summary += " You require this check, so all of your limits have to be tested."
            res.status, res.advice = FAIL, "Pass what the limit needs, or take it back."

    def _first_limit(self, metrics: dict) -> str:
        """Code that sets a limit close to this result, for a check that has none."""
        metric, compare = self.goal
        up, v = compare is lte, metrics.get(metric)
        if finite_or_none(v) is None:
            return ""
        op = compare(with_room(v * (1.05 if up else 0.95), up))
        return f"{{check}}.expect({source(metric)}, vm.{op.code})"

    def _chosen(self) -> list:
        """What a reader has to know when you chose the features, in sentences."""
        both = ("Only looked at", self._only), ("Left out", self._ignored)
        return [f"{start}: {some(columns)}." for start, columns in both if columns]

    def _with_rows(self, ctx: Context, found: Measured, shown: Shown) -> tuple:
        """(the blocks to show, True or False for each row of the current data)."""
        blocks = list(shown.blocks) if ctx.examples else without_examples(shown.blocks)
        index = ctx.current.df.index
        if found.rows is None:  # nothing found, or a check that is about no rows in particular
            return blocks, pd.Series(False, index=index) if self.finds_rows else None
        rows = found.rows if isinstance(found.rows, Rows) else Rows(found.rows)
        if len(rows.hit) != len(index):
            raise ValueError(f"rows needs {len(index)} values, one per row, not {len(rows.hit)}")
        if ctx.examples and rows.limit and rows.hit.any():
            few = take(ctx.current, rows, ctx.names)
            blocks.append(as_table(few, shown.rows, shown.rows_note))
        return blocks, pd.Series(rows.hit, index=index)

    def _judge(self, found: Measured) -> List[tuple]:
        """(condition, its result) for every limit that can be tested. One of yours that can't be
        is there too, and says why."""
        custom, metrics = {c.metric for c in self._custom}, found.metrics
        # Such as the F1 of a class that only the reference has, or one of the reference without it.
        gone = {c for c in custom if c not in metrics and _of_the_other_side(c) in metrics}
        metrics = {**metrics, **dict.fromkeys(gone)}
        base = self.default_conditions(found) if self._use_defaults else []
        out = []
        for c in [*(self._loosened(c) for c in base if c.metric not in custom), *self._custom]:
            if c.metric not in metrics:
                names = ", ".join(sorted(metrics)) or "none"
                raise KeyError(f"No metric named '{c.metric}'. Available: {names}")
            r = judge(c, metrics, *self.label_of(c.metric), found.no_value.get(c.metric, ""))
            if r.status != SKIP or self._is_yours(c):
                out.append((c, r))
        return out

    def _loosened(self, c: Condition) -> Condition:
        """A default limit that gives way to what is usual."""
        if c.metric not in self.usual:
            return c
        return replace(c, op=or_usual(c.op, *self.usual[c.metric]))

    def _is_yours(self, condition: Condition) -> bool:
        return any(condition is own for own in self._custom)

    def _accept(self, judged: List[tuple]) -> str:
        """Code that moves the limits which were broken to where this result passes."""
        judged = [(c, r) for c, r in judged if not r.softened]  # that one gave way already
        lines = []
        for metric in dict.fromkeys(r.metric for _, r in judged if r.status in (FAIL, WARN)):
            for c, op in moved_limits([j for j in judged if j[0].metric == metric]):
                # Your own limit is in your code already. A default gives way to a new one.
                severity = "" if c.severity == FAIL else f", severity={source(c.severity)}"
                start = "" if self._is_yours(c) else "{check}"
                lines.append(f"{start}.expect({source(metric)}, vm.{op}{severity})")
        return "\n".join(lines)


def _of_the_other_side(metric: str) -> str:
    """The name of the same number on the other dataset."""
    name = metric.removeprefix("reference_")
    return f"reference_{metric}" if name == metric else name


def _untested(conditions: Sequence[ConditionResult]) -> list:
    """What to say about the limits that could not be tested, in sentences."""
    return [
        f"Your limit on {c.label} could not be tested, because {c.why}."
        for c in conditions
        if c.status == SKIP
    ]

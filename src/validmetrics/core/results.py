"""What the steps of a check return, and the result that comes out."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral, Number
from typing import Any, List, Optional, Union

import numpy as np
import pandas as pd

from ..display.blocks import reworded
from ..wording import Names
from .coverage import Coverage
from .limits import ConditionResult


class Measured:
    """What a check measured, without words and charts.

    metrics:  the numbers that limits are set on, by name
    rows:     which rows of the current data are behind the finding: True or False for each, or a
              ``display.examples.Rows`` that also says which of them to show
    coverage: what was checked and what had to be left out, for a check that goes through several
              things. It adds the metric ``coverage``
    no_value: why a metric is None, by name, for whoever sets a limit on it
    basis:    what the numbers rest on, such as '25 rows of churn', for a pass that says little
    weak:     why a pass says little, for a check that knows it better than its limits
    data:     all else there is to tell, by name: ``found.share`` is ``found.data["share"]``
    names:    what the two datasets are called
    """

    def __init__(
        self,
        metrics: dict,
        rows: Any = None,
        coverage: Optional[Coverage] = None,
        no_value: Optional[dict] = None,
        basis: str = "",
        weak: str = "",
        **data,
    ):
        self.metrics = {str(name): _as_metric(name, v) for name, v in metrics.items()}
        self.rows, self.data = rows, data
        self.coverage, self.no_value = coverage, no_value or {}
        self.basis, self.weak = basis, weak
        self.names = Names()
        if coverage is not None:
            self.metrics["coverage"] = coverage.share

    def __getattr__(self, name: str) -> Any:
        data = self.__dict__.get("data", {})
        if name not in data:
            raise AttributeError(f"Nothing called {name!r} was measured")
        return data[name]


def _as_metric(name: Any, v: Any) -> Any:
    """A number, a text or None. A check of your own can hand in any type of these."""
    if isinstance(v, (np.generic, np.ndarray)) and np.ndim(v) == 0:
        v = v.item()
    if v is None or v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, (str, bool)):
        return v
    if not isinstance(v, Number) or isinstance(v, complex):
        raise TypeError(f"The metric {name!r} is a {type(v).__name__}, not a number or a text")
    try:
        as_float = float(v)
    except OverflowError:
        return math.inf if v > 0 else -math.inf
    return int(v) if isinstance(v, Integral) else as_float


@dataclass
class Shown:
    """How to tell what was measured.

    summary: the finding in one line, or its sentences as a list, where empty ones don't count
    blocks:  what to draw (see ``display.blocks``)
    notes:   {feature: [(text, whether it is a problem)]}. The report collects them, so that one
             page shows everything known about a feature
    rows:    title of the table with some of the rows behind the finding, and ``rows_note`` below it
    fix:     code that solves the problem, with the current data as ``df`` and ``{rows}`` for the
             rows behind it
    """

    summary: Union[str, List[str]] = ""
    blocks: List[dict] = field(default_factory=list)
    notes: dict = field(default_factory=dict)
    rows: str = "Rows behind this"
    rows_note: str = ""
    fix: str = ""

    def __post_init__(self):
        if not isinstance(self.summary, str):
            self.summary = " ".join(filter(None, self.summary))


@dataclass
class Outcome:
    """What a check of your own returns when it is a function: all of it at once.

    metrics, coverage, summary, blocks and fix are those of ``Measured`` and ``Shown``, and features
    are its notes. ``rows`` tells which rows of the current data are behind the finding, with True
    or False for each.
    """

    metrics: dict
    summary: str = ""
    blocks: List[dict] = field(default_factory=list)
    features: dict = field(default_factory=dict)
    rows: Any = None
    fix: str = ""
    coverage: Optional[Coverage] = None


@dataclass
class CheckResult:
    """What a check found.

    ``data`` has the numbers behind the charts. ``rows`` is True for each row of the current data
    behind the finding: ``df[result.rows]`` are those rows, and ``df[~result.rows]`` all others.
    ``fix`` and ``accept`` are code to copy. One solves the problem. The other moves the limits that
    were broken, or sets a first one where a check has none. ``left_out`` has what could not be
    checked, and why. ``weak`` tells why a pass says little, such as too few rows of a class, and is
    empty otherwise. ``key`` is the name you gave the check, or else its id. In a report, no two
    results have the same. ``certain`` says that a failure is never chance. ``lacks`` tells what an
    error was about: a "column" that isn't there, or the "answers" of the model. It is empty when
    the check itself went wrong. ``original_status`` is "fail" when a limit of the check says so and
    gave way, because the check has a reason to doubt it. The summary tells which, and the status is
    a warning. It is empty otherwise. A limit of yours never gives way.
    """

    id: str
    name: str
    group: str
    status: str
    question: str = ""
    advice: str = ""
    summary: str = ""
    metrics: dict = field(default_factory=dict)
    labels: dict = field(default_factory=dict)
    conditions: List[ConditionResult] = field(default_factory=list)
    blocks: List[dict] = field(default_factory=list)
    detail: str = ""
    seconds: float = 0.0
    features: dict = field(default_factory=dict)
    weight: int = 5
    aka: str = ""
    data: dict = field(default_factory=dict, repr=False)
    rows: Optional[pd.Series] = field(default=None, repr=False)
    fix: str = ""
    accept: str = ""
    left_out: dict = field(default_factory=dict)
    weak: str = ""
    key: str = ""
    certain: bool = False
    lacks: str = ""
    original_status: str = ""
    names: Names = field(default_factory=Names, repr=False)  # what the texts call the datasets

    def __post_init__(self):
        self.key = self.key or self.id

    def __repr__(self) -> str:
        return f"{self.status:<5} {self.name}: {self.summary}"

    def _use_names(self, names: Names):
        """Say what the datasets are called, instead of "the reference" and "the current data"."""
        self.names = names
        self.question, self.advice, self.summary, self.weak = (
            names(text) for text in (self.question, self.advice, self.summary, self.weak)
        )
        self.labels = {k: (names(label), fmt) for k, (label, fmt) in self.labels.items()}
        for c in self.conditions:
            c.label, c.text, c.why = names(c.label), names(c.text), names(c.why)
            c.softened = names(c.softened)
        self.left_out = {name: names(why) for name, why in self.left_out.items()}
        self.features = {
            feature: [(names(text), bad) for text, bad in notes]
            for feature, notes in self.features.items()
        }
        self.blocks = [reworded(b, names) for b in self.blocks]

    def _name_in_code(self, check: str, result: str):
        """Fill in what the check and its result are called where the code will be used."""
        self.accept = self.accept.replace("{check}", check)
        self.fix = self.fix.replace("{rows}", f"{result}.rows")
        for b in self.blocks:
            if b["type"] == "rows":
                b["code"] = f"df[{result}.rows]"

    def _as_report(self):
        from ..report import Report  # builds on this module, so it can't be imported above

        return Report(self.name, [self], {f"{k}_name": v for k, v in self.names.given.items()})

    def _repr_html_(self) -> str:
        return self._as_report()._repr_html_()

    def save_html(self, path) -> str:
        return self._as_report().save_html(path)

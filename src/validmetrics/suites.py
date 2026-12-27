"""A list of checks that makes one report, and the ready-made ones."""

from __future__ import annotations

import copy
from collections import Counter
from typing import Any, List, Optional, Sequence, Union

from . import checks as C
from .core import NOT_APPLICABLE, Check
from .core.check import unpacked
from .data import Context
from .report import Report, feature_profiles
from .snippets import source
from .wording import numbered


class Suite:
    """A named list of checks that produce one report."""

    def __init__(self, name: str, checks: Sequence[Union[Check, Suite]]):
        self.name = name
        self.checks: List[Check] = []
        for c in checks:  # copies, so that a limit for this suite changes no other one
            self.checks += map(copy.copy, c.checks) if isinstance(c, Suite) else [c]
        for c in self.checks:
            if not isinstance(c, Check) or isinstance(c, type):
                raise TypeError(f"{c!r} is not a check. Did you forget the parentheses?")

    def __add__(self, other: Union[Suite, Check]) -> Suite:
        return Suite(self.name, [self, other])

    def without(self, *names: Union[str, type]) -> Suite:
        """Copy of the suite without the given checks: classes, their names, or your own names."""
        drop = {n if isinstance(n, str) else n.__name__ for n in unpacked(names)}
        return Suite(self.name, [copy.copy(c) for c in self.checks if not {c.id, c.name} & drop])

    def require(self, *names: Union[str, type]) -> Suite:
        """Say which checks have to give a verdict (see ``Check.require``)."""
        for name in unpacked(names):
            for c in self._called(name):
                c.require()
        return self

    def __getitem__(self, name: Union[str, type]) -> Check:
        """One of the checks, to change its limits: ``suite["Outliers"].expect(...)``."""
        return self._called(name)[0]

    def _called(self, name: Union[str, type]) -> List[Check]:
        found = [c for c in self.checks if name in (c.id, c.name, type(c))]
        if not found:
            raise KeyError(f"No check {name!r}. Available: {[c.id for c in self.checks]}")
        return found

    def __repr__(self) -> str:
        return f"Suite({self.name!r}, {[c.id for c in self.checks]})"

    def run(
        self,
        current,
        reference=None,
        model: Any = None,
        *,
        seed: int = 0,
        positive=None,
        threshold: Optional[float] = None,
        examples: bool = True,
        about: Optional[dict] = None,
    ):
        """Run every check.

        current:   the data to judge (raw data, a test set, or a new production batch)
        reference: the data to compare with (training set, or an earlier batch). The data quality
                   checks don't look at it
        model:     anything with ``predict`` (and ``predict_proba``); optional when
                   the datasets already hold predictions
        positive:  the positive class for binary problems (default: the last one)
        threshold: call a row positive from this probability on (default: what the model says)
        examples:  False leaves rows of your data out of the report
        about:     what you want to find in the report later, such as {"Model version": "churn 3"}
        """
        if not any(c.compares for c in self.checks):  # then the report is about one dataset too
            reference = None
        ctx = Context.of(current, reference, model, seed, positive, threshold, examples)
        results, unfit = self._results(ctx)
        two = ctx.task == "classification" and len(ctx.classes) == 2
        meta = {
            "current_rows": len(ctx.current),
            "reference_rows": len(ctx.reference) if ctx.reference else None,
            "current_name": ctx.current.name,
            "reference_name": ctx.reference.name if ctx.reference else None,
            "features": len(ctx.current.features),
            "label": next((str(d.label) for d in ctx.sides.values() if d.label is not None), None),
            "task": ctx.task,
            "classes": len(ctx.classes) if ctx.task == "classification" else None,
            "doubts": ctx.doubts,
            "model": type(model).__name__ if model is not None else None,
            "threshold": threshold,
            "positive": ctx.classes[1] if two and ctx.predictions.known() else None,
            "about": {str(k): str(v) for k, v in (about or {}).items()},
            "unfit": unfit,
        }
        return Report(self.name, results, meta, features=feature_profiles(ctx))

    def _results(self, ctx: Context) -> tuple:
        """(what every check found, with code that works for this suite and its report, and the name
        of each check that is for another kind of data: why)."""
        every = [(i, c.evaluate(ctx)) for i, c in enumerate(self.checks)]
        unfit = {r.name: r.summary for _, r in every if r.status == NOT_APPLICABLE}
        found = [(i, r) for i, r in every if r.status != NOT_APPLICABLE]
        ids, keys = (Counter(getattr(r, k) for _, r in found) for k in ("id", "key"))
        for k, (i, r) in enumerate(found):
            called = r.id if ids[r.id] == 1 else r.key
            if keys[r.key] == 1:
                r._name_in_code(f"suite[{source(called)}]", f"report[{source(called)}]")
            else:  # the same check twice without names, so only its place is unique
                r._name_in_code(f"suite.checks[{i}]", f"report.results[{k}]")
        out = [r for _, r in found]
        both = (numbered([getattr(r, k) for r in out]) for k in ("key", "name"))
        for r, key, name in zip(out, *both):
            r.key, r.name = key, name
        return out, unfit


# ---- ready-made ----


def _build(name: str, *groups) -> Suite:
    """A suite of the given checks, each once."""
    return Suite(name, [c() for c in dict.fromkeys(c for g in groups for c in g)])


def integrity_suite() -> Suite:
    """Is the data itself sound? Looks at one dataset, such as raw data before the split."""
    return _build("Data quality", C.INTEGRITY)


def split_suite() -> Suite:
    """Is this train/test split fair? Current is the test set, reference the training set."""
    return _build("Split", C.SPLIT)


def drift_suite() -> Suite:
    """Has the data moved since the reference?"""
    return _build("Drift", C.DRIFT)


def performance_suite() -> Suite:
    """How good is the model, and where does it fail?"""
    return _build("Model quality", C.PERFORMANCE)


def release_suite() -> Suite:
    """Can this model go live? Current is the test set, reference the training set.

    It needs the labels and a model or its predictions, and fails without them.
    """
    leaks = [C.LabelLeakage, C.IdentifierLeakage, *C.SPLIT, C.SchemaMatch]
    quality = [C.MissingPredictions, C.ClassificationQuality, C.RegressionQuality]
    quality += [C.BaselineComparison, C.WeakSegments, C.Calibration, C.RegressionErrors]
    return _build("Release", leaks, quality).require(C.BaselineComparison)


def monitoring_suite() -> Suite:
    """The checks worth repeating on every production batch. ``Monitor`` runs them."""
    data = [C.HiddenMissing, C.DuplicateRows, C.MixedTypes]
    drift = [c for c in C.DRIFT if c is not C.StatisticsChange]
    quality = [C.MissingPredictions, C.ClassificationQuality, C.RegressionQuality, C.WeakSegments]
    return _build("Monitoring", C.BATCH, data, drift, quality)


def full_suite() -> Suite:
    """Everything that needs no settings, before a release."""
    return _build("Full validation", C.INTEGRITY, C.SPLIT, C.DRIFT, C.PERFORMANCE)


SUITES = {
    "integrity": integrity_suite,
    "split": split_suite,
    "drift": drift_suite,
    "performance": performance_suite,
    "release": release_suite,
    "monitoring": monitoring_suite,
    "full": full_suite,
}

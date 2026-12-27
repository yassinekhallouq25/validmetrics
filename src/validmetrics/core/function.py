"""Checks that are a function instead of a class."""

from __future__ import annotations

from typing import Optional, Sequence

from .check import Check
from .results import Measured, Outcome, Shown


class _FunctionCheck(Check):
    def __init__(self, fn, name, group, question, advice, requires, labels):
        super().__init__()
        self._fn = fn
        self.name, self.group, self.question, self.advice = name, group, question, advice
        self.requires, self.labels = requires, labels

    @property
    def id(self):
        return self._fn.__name__

    def measure(self, ctx):
        out = self._fn(ctx)
        try:
            out = out if isinstance(out, Outcome) else Outcome(dict(out))
        except (TypeError, ValueError):
            what = "nothing" if out is None else f"a {type(out).__name__}"
            wanted = "a dict of metrics or an Outcome"
            raise TypeError(f"{self.id} has to return {wanted}, not {what}") from None
        found = Measured(out.metrics, out.rows, out.coverage)
        found.outcome = out
        return found

    def show(self, found):
        out = found.outcome
        return Shown(out.summary, out.blocks, out.features, fix=out.fix)


def check(
    name: str,
    group: str = "Custom",
    question: str = "",
    advice: str = "",
    requires: Sequence[str] = (),
    labels: Optional[dict] = None,
):
    """Turn a function of the context into a check factory.

    The function returns an ``Outcome`` or a plain dict of metrics.
    """

    def wrap(fn):
        def make() -> Check:
            return _FunctionCheck(fn, name, group, question, advice, requires, labels or {})

        make.__name__, make.__qualname__, make.__doc__ = fn.__name__, fn.__qualname__, fn.__doc__
        return make

    return wrap

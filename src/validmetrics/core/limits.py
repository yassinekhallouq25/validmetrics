"""Limits on numbers: what is allowed, whether a result keeps to it, and how to move a limit."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from decimal import Decimal
from numbers import Real
from typing import Any, Callable, List, Optional, Sequence, Union

import numpy as np

from ..snippets import source
from ..wording import fmt_value, unnoticed
from .status import FAIL, INFO, PASS, SKIP, WARN

WEAK = 2  # a pass says little when so many times the change that a limit allows can be chance


class Op:
    """A limit on a metric.

    ``bounds(metrics, name)`` returns the accepted range as (low, high), where
    None leaves a side open, or None when the limit can't be worked out.
    ``code`` is what you write to get this limit. ``weak(metrics, name)`` tells
    whether there are too few rows for a value that keeps to it to mean much.
    """

    def __init__(
        self,
        bounds: Callable,
        strict: bool = False,
        note: Union[str, Callable] = "",
        code: str = "",
        weak: Callable = lambda metrics, name: False,
    ):
        self.bounds, self.strict, self.note, self.code = bounds, strict, note, code
        self.weak = weak

    def __repr__(self) -> str:
        return f"vm.{self.code}" if self.code else object.__repr__(self)

    def test(self, v, metrics, name) -> Optional[bool]:
        found = self.bounds(metrics, name)
        if found is None:
            return None
        lo, hi = found
        if self.strict:
            return (lo is None or v > lo) and (hi is None or v < hi)
        return (lo is None or v >= lo) and (hi is None or v <= hi)

    def needs_reference(self, metrics, name) -> bool:
        """Whether this limit comes from the reference, so that it is another one without it."""
        alone = {k: v for k, v in metrics.items() if not k.startswith("reference_")}
        try:
            return self.bounds(alone, name) != self.bounds(metrics, name)
        except Exception:  # one of your own, which can't do without it
            return True

    def breach(self, fmt, metrics, name) -> str:
        """The range that breaks the limit, in words: 'above 5%'."""
        lo, hi = self.bounds(metrics, name)
        if lo is not None and lo == hi:
            text = f"if it is not {fmt_value(lo, fmt)}"
        else:
            low, high = ("at or below", "at or above") if self.strict else ("below", "above")
            sides = [f"{low} {fmt_value(lo, fmt)}"] if lo is not None else []
            sides += [f"{high} {fmt_value(hi, fmt)}"] if hi is not None else []
            text = " or ".join(sides)
        note = self.note(metrics, name) if callable(self.note) else self.note
        return text + (f" ({note})" if note else "")


def _number(x: Any, what: str = "A limit") -> Any:
    """The same number. With None or nan, a limit would hold for everything or for nothing."""
    known = isinstance(x, (Real, Decimal, np.number)) and not isinstance(x, (bool, np.bool_))
    if not known or x != x:
        raise ValueError(f"{what} has to be a number, not {x!r}")
    return x


def _tolerance(x: Any) -> Any:
    if _number(x, "A tolerance") < 0:
        raise ValueError(f"A tolerance can't be below 0, such as {x!r}")
    return x


def lt(x) -> Op:
    _number(x)
    return Op(lambda m, k: (None, x), strict=True, code=f"lt({source(x)})")


def lte(x) -> Op:
    _number(x)
    return Op(lambda m, k: (None, x), code=f"lte({source(x)})")


def gt(x) -> Op:
    _number(x)
    return Op(lambda m, k: (x, None), strict=True, code=f"gt({source(x)})")


def gte(x) -> Op:
    _number(x)
    return Op(lambda m, k: (x, None), code=f"gte({source(x)})")


def eq(x) -> Op:
    _number(x)
    return Op(lambda m, k: (x, x), code=f"eq({source(x)})")


def between(lo, hi) -> Op:
    if _number(lo) > _number(hi):
        raise ValueError(f"between() needs the lower end first, not {lo!r} and {hi!r}")
    return Op(lambda m, k: (lo, hi), code=f"between({source(lo)}, {source(hi)})")


def finite_or_none(v: Any) -> Any:
    """The same value, or None for a number that isn't finite. A result holds no such number, and
    neither does a file of JSON."""
    return None if isinstance(v, float) and not math.isfinite(v) else v


def _reference(m, k):
    return finite_or_none(m.get(f"reference_{k}"))


def no_worse_than_reference(
    tolerance: float = 0.1, higher_is_better: bool = True, errors: float = 2.33
) -> Op:
    """Allow the metric to be worse than on the reference by ``tolerance`` (relative).

    When a check reports how uncertain a score is (``noise.<metric>``), a drop also
    has to exceed ``errors`` standard errors. Scores on small samples move a lot; the
    default lets chance through about once in a hundred times. When twice the ``tolerance``
    could still be chance, a pass says little, and the result tells the reader.
    """

    _tolerance(tolerance), _tolerance(errors)

    def rooms(m, k):
        ref = _reference(m, k)
        both = (finite_or_none(m.get(f"{side}noise.{k}")) or 0.0 for side in ("", "reference_"))
        noise = math.hypot(*both)
        return ref, None if ref is None else abs(ref) * tolerance, errors * noise

    def bounds(m, k):
        ref, room, noise = rooms(m, k)
        if ref is None:
            return None
        room = max(room, noise)
        return (ref - room, None) if higher_is_better else (None, ref + room)

    def note(m, k):
        _, room, noise = rooms(m, k)
        if room >= noise:
            return f"{tolerance:.0%} worse than the reference"
        return "worse than chance explains with this many rows"

    def weak(m, k):
        ref, room, noise = rooms(m, k)
        return bool(ref) and noise >= WEAK * room

    settings = "" if higher_is_better else ", higher_is_better=False"
    settings += "" if errors == 2.33 else f", errors={source(errors)}"
    code = f"no_worse_than_reference({source(tolerance)}{settings})"
    return Op(bounds, note=note, code=code, weak=weak)


def near_reference(tolerance: float = 0.1) -> Op:
    """Allow the metric to move from the reference by ``tolerance`` (relative) either way."""
    _tolerance(tolerance)

    def bounds(m, k):
        ref = _reference(m, k)
        return None if ref is None else (ref - abs(ref) * tolerance, ref + abs(ref) * tolerance)

    note = f"{tolerance:.0%} from the reference"
    return Op(bounds, note=note, code=f"near_reference({source(tolerance)})")


def no_more_than_chance(beyond: float = 0.01) -> Op:
    """Allow a share to be ``beyond`` above what chance explains.

    A check reports the most that chance explains as ``chance.<metric>``. In a table with few
    different values, for example, many rows are equal anyway.
    """
    _tolerance(beyond)

    def bounds(m, k):
        most = min(1.0, (m.get(f"chance.{k}") or 0.0) + beyond)
        return (None, most) if most else (0.0, 0.0)

    def note(m, k):
        chance = m.get(f"chance.{k}")
        return f"chance explains up to {fmt_value(chance, 'pct')}" if chance else ""

    return Op(bounds, note=note, code=f"no_more_than_chance({source(beyond)})")


def or_usual(op: Op, low: float, high: float) -> Op:
    """The same limit, moved to where normal data goes anyway. It is never stricter than ``op``.

    low, high: how far the metric went in parts of the reference in which nothing was wrong
    """

    def moved(m, k):
        """(whether the limit gave way, its two ends)"""
        found = op.bounds(m, k)
        if found is None:
            return False, None
        lo, hi = found
        ends = lo if lo is None else min(lo, low), hi if hi is None else max(hi, high)
        if lo == hi == 0 <= low:  # nothing lies below zero
            return high > 0, (None, high) if high > 0 else found
        return ends != (lo, hi), ends

    def note(m, k):
        gave_way = moved(m, k)[0]
        own = op.note(m, k) if callable(op.note) else op.note
        return "the reference goes that far by itself" if gave_way else own

    out = Op(lambda m, k: moved(m, k)[1], op.strict, note, op.code, op.weak)

    def test(v, m, k):  # a value that normal data had is fine, also under a strict limit
        known = moved(m, k)[0] and low <= v <= high
        return True if known else Op.test(out, v, m, k)

    out.test = test
    return out


@dataclass
class Condition:
    metric: str
    op: Op
    severity: str = FAIL
    softened: str = ""  # why it only warns, where it would fail otherwise

    def only_warns(self, why: str) -> Condition:
        """The same limit, which no longer fails. The result tells that it would have.

        why: goes on after "because", such as 'the model probably knows the reference by heart'
        """
        return replace(self, softened=why) if self.severity == FAIL else self


@dataclass
class ConditionResult:
    status: str
    metric: str
    label: str
    value: Any
    text: str
    severity: str = FAIL
    low: Optional[float] = None
    high: Optional[float] = None
    fmt: str = "num"
    why: str = ""  # it could not be tested, or why there is no value
    weak: bool = False  # it held, but with so few rows that a real change could hide
    softened: str = ""  # why it only warned, where its limit would fail


# ---- does a result keep to its limits? ----


def judge(c: Condition, metrics: dict, label: str, fmt: str, no_value: str = "") -> ConditionResult:
    """Test one limit. When that is impossible, the result has the status 'skip' and says why.

    An infinite value can break a limit, but it never keeps to one. It is no measurement, and often
    comes from a division by zero.

    no_value: why the metric has no value, if a check knows
    """
    value, ends = metrics[c.metric], c.op.bounds(metrics, c.metric)
    empty = ends is not None and not _has_an_end(ends)
    ends = None if empty else ends
    gone = value is None or isinstance(value, float) and math.isnan(value)
    severity = WARN if c.softened else c.severity
    result = ConditionResult(SKIP, c.metric, label, finite_or_none(value), "", severity, fmt=fmt)
    result.softened = c.softened
    if ends is not None:
        verb = "Fails" if c.severity == FAIL else "Warns"
        result.text = f"{verb} {c.op.breach(fmt, metrics, c.metric)}"
        result.text += ", but only warns here" if c.softened else ""
    if gone or ends is None:
        why = "the limit has no number" if empty else "the reference has no value for it"
        result.why = (no_value or "it has no value here") if gone else why
        return result
    result.low, result.high = ends
    held = c.op.test(value, metrics, c.metric)
    if finite_or_none(value) is None:
        result.why = no_value or "it is infinite"
        result.status = SKIP if held else severity
        return result
    result.status = PASS if held else severity
    result.weak = held and c.op.weak(metrics, c.metric)
    return result


def _has_an_end(ends: tuple) -> bool:
    """Whether a range says anything. A limit of your own can come without a number."""
    given = [v for v in ends if v is not None]
    return bool(given) and all(v == v for v in given)


def verdict(results: Sequence[ConditionResult]) -> str:
    """The status of a check with these limits. One that could not be tested needs a look."""
    seen = {WARN if r.status == SKIP else r.status for r in results}
    return next((s for s in (FAIL, WARN, PASS) if s in seen), INFO)


def why_weak(results: Sequence[ConditionResult], basis: str) -> str:
    """Why a pass says little, in a sentence. Empty when it can be trusted.

    basis: what the numbers rest on, such as '25 rows of churn'
    """
    r = next((r for r in results if r.weak), None)
    if r is None:
        return ""
    side, end = ("above", r.high) if r.low is None else ("below", r.low)
    return unnoticed(basis, f"{r.label} {side} {fmt_value(end, r.fmt)}")


# ---- limits that would let a result pass ----


def moved_limits(judged: Sequence[tuple]) -> List[tuple]:
    """New limits for one metric, as (condition, code). Those that were broken move to where its
    value passes, and those that held stay.

    judged: (condition, its result) for every limit on the metric
    """
    if any(r.value is None for _, r in judged):
        return []  # it was infinite, and no limit is that far away
    failed = any(r.status == FAIL for _, r in judged)
    held = [r for _, r in judged if r.status == PASS and r.severity == FAIL]
    out = []
    for c, r in judged:
        if r.status == PASS:
            out.append((c, c.op.code))
        elif isinstance(r.value, Real) and not (failed and r.severity == WARN):
            up = r.high is not None and r.value >= r.high
            new = with_room(float(r.value), up)
            if r.severity == FAIL or not any(_as_loose(new, up, f) for f in held):
                out.append((c, _bound(new, up, r.low, r.high)))
    return out if all(code for _, code in out) else []


def with_room(v: float, up: bool) -> float:
    """The next round number above or below, so that the limit leaves a little room."""
    if v == 0 or v.is_integer() and abs(v) < 10:
        return v
    if 0.9 < v < 1 and not up:  # a share close to 100%
        return float(f"{1 - with_room(1 - v, True):.6g}")
    step = 10.0 ** math.floor(math.log10(abs(v))) / 2
    steps = math.ceil(v / step - 1e-9) if up else math.floor(v / step + 1e-9)
    return float(f"{steps * step:.6g}")


def _as_loose(new: float, up: bool, fail: ConditionResult) -> bool:
    """Would a warning at the new limit come no earlier than this failure?"""
    end = fail.high if up else fail.low
    return end is not None and (new >= end if up else new <= end)


def _bound(new: float, up: bool, low: Optional[float], high: Optional[float]) -> str:
    """Code for a limit with one end moved."""
    other = low if up else high
    if other is None or low == high == 0:
        return f"{'lte' if up else 'gte'}({source(new)})"
    ends = (float(f"{other:.4g}"), new) if up else (new, float(f"{other:.4g}"))
    return f"between({source(ends[0])}, {source(ends[1])})"

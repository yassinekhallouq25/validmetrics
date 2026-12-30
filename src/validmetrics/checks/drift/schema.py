"""Drift of the columns: which ones are there, and what they hold."""

from __future__ import annotations

from typing import NamedTuple

from pandas.api import types as pt

from ...calc.kinds import DATE, KIND_WORDS, NUM
from ...calc.text import new_format
from ...calc.values import is_number, is_yes_or_no
from ...core import FAIL, WARN, Condition, Measured, Shown, eq
from ...display import blocks as B
from ...errors import Unavailable
from ...wording import says, some
from .base import DriftCheck


class _Retyped(NamedTuple):
    column: str
    before: str
    now: str


class SchemaMatch(DriftCheck):
    name = "Schema"
    weight = 10
    certain = True
    question = "Does the current data have the columns and types the reference had?"
    advice = (
        "Fix this before reading any other result. Missing or retyped columns make the "
        "comparisons unreliable."
    )
    labels = {
        "missing_columns": ("Missing columns", "int"),
        "new_columns": ("Unexpected columns", "int"),
        "changed_types": ("Columns with a changed type", "int"),
        "changed_formats": ("IDs or codes that are written in another way", "int"),
    }

    def default_conditions(self, found):
        return [
            Condition("missing_columns", eq(0), FAIL),
            Condition("changed_types", eq(0), WARN),
            Condition("changed_formats", eq(0), WARN),
            Condition("new_columns", eq(0), WARN),
        ]

    def measure(self, ctx):
        now, old = ctx.current, ctx.reference
        if not now.features and not old.features:
            raise Unavailable("Needs a feature")
        lost = [c for c in old.features if c not in now.features]
        new = [c for c in now.features if c not in old.features]
        retyped = []
        for c in ctx.shared_features:
            if not all(ds.df[c].notna().any() for ds in (old, now)):
                continue  # an empty column has no type, and other checks tell that it is empty
            before, after = self._type(old, c), self._type(now, c)
            if before != after and {before, after} != {"category", "text"}:
                retyped.append(_Retyped(str(c), before, after))
        both = None not in (old.index, now.index) and self._looks_at(now.index)
        ids = [now.index] if both else []
        rewritten = [
            _Retyped(str(c), *change)
            for c, d in [*((c, c) for c in ctx.shared_features), *((c, old.index) for c in ids)]
            if str(c) not in {r.column for r in retyped}
            and (change := new_format(old.df[d], now.df[c]))
        ]
        metrics = {
            "missing_columns": len(lost),
            "new_columns": len(new),
            "changed_types": len(retyped),
            "changed_formats": len(rewritten),
        }
        return Measured(
            metrics,
            lost=lost,
            new=new,
            retyped=retyped,
            rewritten=rewritten,
            expected=len(old.features),
        )

    def show(self, found):
        rows = [[str(c), "missing", ""] for c in found.lost]
        rows += [[str(c), "unexpected", ""] for c in found.new]
        rows += [[c, "type changed", f"{before} to {now}"] for c, before, now in found.retyped]
        rows += [
            [c, "written in another way", f"such as {now}, before {before}"]
            for c, before, now in found.rewritten
        ]
        if not rows:
            return Shown(f"All {found.expected} columns match the reference.")
        cols = [("Column", "feature"), ("Problem", "str"), ("Detail", "str")]
        summary = [f"{says(len(rows), 'column', 'differ')} from the reference."]
        if found.lost:
            summary.append(f"Missing: {some(found.lost, 3)}.")
        if found.new:
            summary.append(f"Unexpected: {some(found.new, 3)}.")
        if found.retyped:
            c, before, now = found.retyped[0]
            summary.append(f"{c} went from {before} to {now}.")
        if found.rewritten:
            c, before, now = found.rewritten[0]
            summary.append(f"{c} is written in another way: {now} instead of {before}.")
        return Shown(summary, [B.table("Differences", cols, rows)])

    @staticmethod
    def _type(ds, column) -> str:
        s = ds.df[column]
        # Few distinct values can turn a number into a category; that alone is not a type change.
        if is_number(s) or is_yes_or_no(s):
            return KIND_WORDS[NUM]
        kind = ds.kind(column)
        as_text = kind == DATE and not pt.is_datetime64_any_dtype(s)
        return "date as text" if as_text else KIND_WORDS[kind]

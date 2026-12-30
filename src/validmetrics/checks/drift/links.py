"""Drift of what goes together: features with each other, and features with the label."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from ...calc.kinds import CAT, NUM
from ...calc.relations import (
    associations,
    column_power,
    least_change,
    link_noise,
    shared_rows,
    turned_around,
)
from ...calc.significance import beyond_chance, dealt_again
from ...calc.values import as_str, categories, distinct
from ...core import WARN, WEAK, Condition, Coverage, Measured, Shown, eq, lt
from ...display import blocks as B
from ...display.examples import pairs_to_draw
from ...errors import Unavailable
from ...wording import fmt_value, numbered, plural, rows_of, some, unnoticed
from ..shared.links import how_measured, with_label
from .base import SIDES, DriftCheck


class _Change(NamedTuple):
    feature: str
    other: str
    before: float
    now: float


def _steady(s: pd.Series, where: str, least: int = 10) -> str:
    """Why nobody can tell what a column goes together with: nearly all of its rows are the same."""
    if s.isna().all():
        return f"no values in {where}"
    if len(s) - categories(s).value_counts().iloc[0] >= least:
        return ""
    return f"hardly varies in {where}" if len(s) >= 2 * least else "too few rows to tell"


class CorrelationChange(DriftCheck):
    name = "Change in correlations"
    aka = "correlation drift"
    question = "Do features still move together the way they did?"
    advice = (
        "Check how both columns are made. When a correlation breaks, one of them is often "
        "computed or joined differently now."
    )
    labels = {
        "max_link_change": ("Largest change in a correlation", "num"),
        "changed_links": ("Changed correlations", "int"),
    }

    def __init__(self, limit: float = 0.2, max_columns: int = 40):
        super().__init__()
        self.limit, self.max_columns = limit, max_columns

    def default_conditions(self, found):
        return [Condition("changed_links", eq(0), WARN)]

    def measure(self, ctx):
        old, now, kinds, left_out = self._tables(ctx)
        cols = list(old.columns)
        before, after = associations(old, kinds), associations(now, kinds)
        chance, (i, j) = self._chance(old, now, kinds), np.triu_indices(len(cols), 1)
        every, unknown = len(cols) + len(left_out), np.isnan(after - before)
        for a, b in zip(i, j):
            if unknown[a, b]:
                left_out[f"{cols[a]} and {cols[b]}"] = "too few rows have both"
        seen = int((~unknown[i, j]).sum())
        coverage = Coverage("pair", seen, left_out, every * (every - 1) // 2)
        gap = np.nan_to_num(after - before)
        order = np.argsort(-np.abs(gap[i, j]))
        pairs = np.column_stack([i, j])[order]
        pairs = pairs[[abs(gap[a, b]) > max(self.limit, chance[a, b]) for a, b in pairs]]
        changed = [
            _Change(str(cols[a]), str(cols[b]), float(before[a, b]), float(after[a, b]))
            for a, b in pairs[self._holds(ctx, old, now, kinds, pairs)]
        ]
        # The columns that changed most fit in a picture, in their original order.
        most = np.abs(gap).max(axis=1)
        drawn = [cols[k] for k in np.sort(np.argsort(-most, kind="stable")[:16])]
        sample = {"current": now[drawn], "reference": old[drawn]}
        return Measured(
            {"max_link_change": float(np.abs(gap[i, j]).max()), "changed_links": len(changed)},
            coverage=coverage,
            before=pd.DataFrame(before, cols, cols),
            now=pd.DataFrame(after, cols, cols),
            changed=changed,
            kinds=kinds,
            drawn=drawn,
            sample=pairs_to_draw(sample, kinds, seed=ctx.seed) if ctx.examples else None,
        )

    @staticmethod
    def _chance(old: pd.DataFrame, now: pd.DataFrame, kinds: dict) -> np.ndarray:
        """How much each correlation can change by chance."""
        cols, sides = list(old.columns), (old, now)
        levels = [
            0 if kinds[c] == NUM else min(31, max(map(distinct, (old[c], now[c])))) for c in cols
        ]
        rows, out = [shared_rows(side, kinds) for side in sides], np.zeros((len(cols), len(cols)))
        for i, j in zip(*np.triu_indices(len(cols), 1)):
            out[i, j] = np.hypot(*(link_noise(levels[i], levels[j], n[i, j]) for n in rows))
        return out

    @staticmethod
    def _holds(ctx, old, now, kinds: dict, pairs: np.ndarray) -> np.ndarray:
        """True for each pair that changed by more than chance explains. A few rows, such as those
        with nothing in them, can link two columns in a large table. In a small one, they can be
        gone by chance."""
        if not len(pairs):
            return np.zeros(0, dtype=bool)
        old, now = ctx.sample(old, 2000), ctx.sample(now, 2000)
        rows = pd.concat([old, now], ignore_index=True)

        def differ(first, some):
            was, is_now = (associations(rows[side], kinds, pairs[some]) for side in (first, ~first))
            return (is_now - was)[tuple(pairs[some].T)]

        every = old.shape[1] * (old.shape[1] - 1) // 2
        return beyond_chance(differ, len(pairs), dealt_again(len(old), len(now), ctx.seed), every)

    def _tables(self, ctx) -> tuple:
        """(reference, current, kinds, {column: why it is left out}). The label and the prediction
        are in there like features."""
        features = [c for c in ctx.frames.columns() if ctx.frames.base(c) == c]
        kinds = {c: ctx.frames.kinds[c] for c in features}
        old, now = (ctx.frames.of(side)[features].copy() for side in SIDES)
        roles = {"the label": ctx.current.label, "the prediction": ctx.current.prediction}
        for role, column in roles.items():
            if column is not None and column in ctx.reference.df:
                role = numbered([*map(str, old), role])[-1]  # when a feature is called that
                kinds[role] = CAT if ctx.task == "classification" else NUM
                old[role] = ctx.reference.df[column].to_numpy()
                now[role] = ctx.current.df[column].to_numpy()
        old, now = ctx.sample(old, 10000), ctx.sample(now, 10000)
        left_out = {}
        for c in old:
            why = _steady(old[c], SIDES["reference"]) or _steady(now[c], SIDES["current"])
            if why:
                left_out[c] = why
        vary = [c for c in features if c not in left_out]
        if len(vary) < 2:
            raise Unavailable("Needs at least two features that vary")
        for c in vary[self.max_columns :]:
            left_out[c] = f"only the first {self.max_columns} are"
        cols = [c for c in old if c not in left_out]
        return old[cols], now[cols], kinds, left_out

    def show(self, found):
        matrix, changed, notes = self._matrix(found), found.changed, {}
        if not changed:
            return Shown("Features still move together as before.", [matrix])
        for a, b, was, is_now in changed:
            for one, other in ((a, b), (b, a)):
                went = f"went from {fmt_value(was)} to {fmt_value(is_now)}"
                text = f"Correlation with {other} {went}"
                notes.setdefault(one, []).append((text, True))
        head = [("Feature", "feature"), ("With", "feature"), ("Before", "num"), ("Now", "num")]
        largest = f"{changed[0].feature} and {changed[0].other}"
        many = plural(len(changed), "correlation")
        table = B.table("Changed correlations", head, [list(c) for c in changed])
        return Shown(f"{many} changed. The largest is between {largest}.", [matrix, table], notes)

    @staticmethod
    def _matrix(found) -> dict:
        names = [str(c) for c in found.drawn]
        was, is_now = (
            table.loc[found.drawn, found.drawn].to_numpy() for table in (found.before, found.now)
        )
        diagonal = np.eye(len(names), dtype=bool)
        broken = {frozenset(c[:2]) for c in found.changed}
        details = [
            [f"{fmt_value(float(a))} before, {fmt_value(float(b))} now" for a, b in zip(*both)]
            for both in zip(was, is_now)
        ]
        note = how_measured([found.kinds[c] for c in found.drawn])
        return B.matrix(
            "Change in correlations",
            names,
            names,
            np.where(diagonal, np.nan, is_now - was),
            "div",
            top=max(0.5, found.metrics["max_link_change"]),
            marks=[
                p
                for p in np.argwhere(~diagonal).tolist()
                if frozenset(names[k] for k in p) in broken
            ],
            details=details,
            pairs=found.sample,
            note=f"Outlined: changed by more than the limit. {note}" if found.changed else note,
        )


class _Moved(NamedTuple):
    column: Any
    feature: Any  # what the column belongs to: a text has several, one per property
    aspect: str
    before: float
    now: float
    change: float  # 0 when it is within the noise of the measurement


class PowerChange(DriftCheck):
    name = "Change in predictive power"
    aka = "feature label correlation change, predictive power score, PPS"
    question = "Does each feature tell as much about the label as it did before?"
    advice = (
        "Look at how this feature is produced. If it was strong on the reference and is "
        "weak now, it may have leaked the label or changed its meaning."
    )
    requires = ("label", "reference_label")
    labels = {
        "max_change": ("Largest change in single-feature power", "pct"),
        "turned_features": ("Features whose link with the label turned around", "int"),
    }
    MUCH = 0.2  # from here on a change counts

    def default_conditions(self, found):
        return [
            Condition("max_change", lt(self.MUCH), WARN),
            Condition("turned_features", eq(0), WARN),
        ]

    def measure(self, ctx):
        frames = ctx.frames
        left_out = {
            c: f"no values in {where}"
            for side, where in SIDES.items()
            for c in frames.columns()
            if frames.of(side)[c].isna().all()
        }
        cols = [c for c in frames.columns() if c not in left_out]
        coverage = Coverage("feature", len(cols), left_out)
        sides = [with_label(ctx, side, frames.of(side)[cols]) for side in SIDES]
        (old, old_error), (now, error) = (self._power(ctx, *side) for side in sides)
        gap = {c: now[c] - old[c] for c in cols}
        # A change counts only when it exceeds the noise of both measurements.
        clear = [c for c in cols if abs(gap[c]) > 3 * np.hypot(old_error[c], error[c])]
        real = {c: gap[c] for c in self._hold(ctx, sides, clear)}
        told = [c for c in cols if old[c] > 3 * old_error[c] and now[c] > 3 * error[c]]
        turned = self._turned(ctx, sides, told)
        moved = [
            _Moved(c, frames.base(c), frames.aspect(c), old[c], now[c], real.get(c, 0.0))
            for c in cols
        ]
        moved.sort(key=lambda m: (-abs(m.change), -abs(m.now - m.before)))
        weak = self._weak(*(label for _, label in sides), ctx.task)
        change = {"max_change": abs(moved[0].change), "turned_features": len(turned)}
        return Measured(change, coverage=coverage, weak=weak, columns=moved, turned=turned)

    @staticmethod
    def _turned(ctx, sides: list, columns: list) -> list:
        """The features that tell something about the label on both sides, and now the opposite."""
        if not columns:
            return []
        before, now = ((table[columns], label) for table, label in sides)
        return turned_around(before, now, ctx.frames.kinds, ctx.task, ctx.seed)

    def _weak(self, before: pd.Series, now: pd.Series, task: str) -> str:
        """Why a pass says little: when twice the change that counts can be chance."""
        before, now, basis = categories(before), categories(now), plural(len(now), "row")
        least = least_change(before, now, task)
        if least < WEAK * self.MUCH:
            return ""
        if task == "classification":
            basis = rows_of({c: int((now == c).sum()) for c in sorted({*before, *now})})
        return unnoticed(basis, f"a change of {fmt_value(least, 'pct')} or more")

    @staticmethod
    def _power(ctx, table, label) -> tuple:
        return column_power(table, label, ctx.frames.kinds, ctx.task, ctx.seed)

    def _hold(self, ctx, sides: list, columns: list) -> list:
        """Those whose power changed by more than chance explains. With a handful of rows in a
        class, a feature can seem to say nothing about it."""
        if not columns:
            return []
        table, label = map(pd.concat, zip(*sides))

        def differ(first, some):
            names = [columns[k] for k in some]
            old, now = (self._power(ctx, table[names][m], label[m])[0] for m in (first, ~first))
            return np.array([now[c] - old[c] for c in names])

        classes = as_str(label) if ctx.task == "classification" else None
        deals = dealt_again(*(len(y) for _, y in sides), ctx.seed, classes)
        held = beyond_chance(differ, len(columns), deals, comparisons=sides[0][0].shape[1])
        return [columns[k] for k in np.flatnonzero(held)]

    def show(self, found):
        def went(m):
            return f"{fmt_value(m.before, 'pct')} to {fmt_value(m.now, 'pct')}"

        columns, top = found.columns, found.columns[0]
        items = [
            B.item(str(m.column), m.now, ref=m.before, flag=abs(m.change) >= self.MUCH)
            for m in columns[:20]
        ]
        notes = {
            str(m.feature): [(f"{m.aspect}Power over the label moved from {went(m)}", True)]
            for m in columns
            if abs(m.change) >= self.MUCH
        }
        names = list(dict.fromkeys(str(m.feature) for m in columns if m.column in found.turned))
        for name in names:
            notes.setdefault(name, []).append(("Its link with the label turned around", True))
        summary = "No feature changed beyond the noise of the measurement."
        if top.change:
            summary = f"{top.column} went from {went(top)}, the largest change."
        chart = B.bars(
            "Predictive power, before and now",
            items,
            "pct",
            legend=True,
            features=True,
            note="This compares how much a feature tells. When it tells the opposite of before, "
            "the text above says so.",
        )
        turned = f"The link with the label turned around for {some(names)}." if names else ""
        if turned and not top.change:
            summary = ""
        return Shown([turned, summary], [chart], notes)

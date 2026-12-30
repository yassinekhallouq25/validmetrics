"""Drift of categories and classes: those that the reference never had."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from scipy import stats as sps

from ...calc.kinds import CAT
from ...calc.spelling import likely_typos, spelling, surely_the_same
from ...calc.values import as_str, with_places
from ...core import FAIL, WARN, Condition, Coverage, Measured, Shown, eq, lte
from ...display import blocks as B
from ...display.examples import Rows, marked
from ...errors import Unavailable
from ...snippets import replacing
from ...wording import MAY_DIFFER, clip, fmt_value, says, some
from .base import SIDES, DriftCheck


class _New(NamedTuple):
    """What a column holds that the reference never had."""

    column: Any
    share: float  # of the rows
    different: int
    common: list  # the most common new values
    twins: dict  # {new value: the known one that it looks like}
    same: dict  # those of them that can only mean the same
    unexpected: float  # share of the rows, or 0 when many rare values explain it
    behind: np.ndarray  # True for the rows behind it
    only_twins: bool  # whether those rows have nothing but other spellings


class _Gone(NamedTuple):
    column: str
    category: str
    share: float  # in the reference


class NewCategories(DriftCheck):
    name = "New categories"
    aka = "category mismatch train test, string mismatch comparison"
    certain = True
    question = "Does the current data contain categories the reference never had?"
    advice = (
        "Decide how the model should treat unseen values, and check the encoder does not fail or "
        "guess silently."
    )
    requires = ("reference", "categorical")
    finds_rows = True
    labels = {
        "new_category_share": ("Highest share of rows with a new category", "pct"),
        "unexpected_share": ("Highest share beyond what rare values explain", "pct"),
        "affected_columns": ("Columns affected", "int"),
        "vanished_categories": ("Categories that disappeared", "int"),
    }

    def default_conditions(self, found):
        return [
            Condition("unexpected_share", eq(0), WARN),
            Condition("unexpected_share", lte(0.05), FAIL),
        ]

    def measure(self, ctx):
        cols, size = ctx.features_of(CAT), len(ctx.current)
        if not cols:
            raise Unavailable("Needs a categorical feature")
        columns, gone, left_out = [], [], {}
        for c in cols:
            sides = [with_places(ctx.frames.of(side)[c]) for side in SIDES]
            old, now = (pd.Series(as_str(s), index=s.index, dtype=object) for s in sides)
            if now.empty:
                left_out[c] = "no values in the current data"
                continue
            known = old.value_counts()
            gone += self._vanished(c, known, now)
            if not now.isin(known.index).all():
                columns.append(self._new_in(c, known, now, size, len(cols)))
        columns.sort(key=lambda c: -c.share)
        shown = [c for c in columns if c.unexpected] or columns  # all, when none is a problem
        metrics = {
            "new_category_share": columns[0].share if columns else 0.0,
            "unexpected_share": max((c.unexpected for c in columns), default=0.0),
            "affected_columns": len(columns),
            "vanished_categories": len(gone),
        }
        return Measured(
            metrics,
            Rows.with_cells(size, {c.column: c.behind for c in shown}),
            Coverage("feature", len(cols) - len(left_out), left_out),
            columns=columns,
            gone=gone,
            respelled=[c for c in shown if c.twins],
            only_respelled=all(c.only_twins for c in shown),
        )

    @staticmethod
    def _vanished(column, known: pd.Series, now: pd.Series) -> list:
        """Categories that are gone, although they were too common for that to be chance."""
        share, here = known / max(1, known.sum()), set(now)
        often = share[share * len(now) >= 10]
        return [_Gone(str(column), k, float(v)) for k, v in often.items() if k not in here]

    def _new_in(self, column, known: pd.Series, now: pd.Series, size: int, columns: int) -> _New:
        fresh = now[~now.isin(known.index)]
        alike = self._alike(known.index, fresh.unique())
        slips = likely_typos(known.add(fresh.value_counts(), fill_value=0))
        alike.update((v, [slips[v]]) for v in fresh.unique() if v in slips and v not in alike)
        twins = {v: some[0] for v, some in alike.items()}
        respelled = fresh[fresh.isin(list(twins))]
        # Chance explains new rare values, but not a new spelling of a known one.
        truly = len(fresh) - len(respelled)
        usual = self._is_usual(known, int(known.sum()), truly, len(now), columns)
        behind = respelled if usual and len(respelled) else fresh
        return _New(
            column,
            len(fresh) / size,
            fresh.nunique(),
            list(fresh.value_counts().index[:6]),
            twins,
            {v: some[0] for v, some in alike.items() if surely_the_same([v, *some])},
            0.0 if usual and not len(respelled) else len(behind) / size,
            marked(behind.index, size),
            len(twins) == behind.nunique(),
        )

    @staticmethod
    def _alike(known, fresh) -> dict:
        """{new value: the known ones that it can be another spelling of}, in the order of known."""
        groups: dict = {}
        for v in known:
            groups.setdefault(spelling(v), []).append(v)
        found = {v: groups.get(spelling(v)) for v in fresh}
        return {v: some for v, some in found.items() if some}

    @staticmethod
    def _is_usual(known: pd.Series, size: int, fresh: int, rows: int, columns: int) -> bool:
        """Could this many new values be normal for a column with many rare ones?

        Good-Turing: the share of categories seen once estimates how often the next value is new.
        The beta-binomial adds that this estimate is itself uncertain.
        """
        once = int((known == 1).sum())
        luck = sps.betabinom.sf(fresh - 1, rows, once + 1, size - once + 1)
        return luck >= 0.01 / columns

    def show(self, found):
        what = "of rows have a category the reference never had"
        notes = {
            str(c.column): [(f"{fmt_value(c.share, 'pct')} {what}", c.unexpected > 0)]
            for c in found.columns
        }
        summary = self._said(found.columns) if found.columns else "No unseen categories."
        same = {c.column: c.same for c in found.respelled if c.same}
        return Shown(
            summary,
            [*self._new(found.columns), *self._gone(found.gone)],
            notes,
            rows="Rows with a new category",
            fix=replacing(same) if found.only_respelled else "",
        )

    @staticmethod
    def _said(columns: list) -> str:
        odd = [c for c in columns if c.unexpected]
        if not odd:
            return "Some rare categories are new, but no more than usual."
        top = next((c for c in odd if c.twins), odd[0])
        value, twin = next(iter(top.twins.items()), (top.common[0], None))
        shown = value if len(value) <= 60 else clip(value, 60)  # its spaces can be what is new
        looks = f", which looks like '{twin}'" if twin is not None else ""
        many = f"{len(odd)} columns have categories the reference never had. "
        return (
            f"{many if len(odd) > 1 else ''}{fmt_value(top.unexpected, 'pct')} of rows have a new "
            f"category in {top.column}, such as '{shown}'{looks}."
        )

    @staticmethod
    def _new(columns: list) -> list:
        if not columns:
            return []
        cols = [
            ("Column", "feature"),
            ("Share of rows", "pct"),
            ("New values", "int"),
            ("Most common", "str"),
            ("Usual for this column", "str"),
            ("Looks like", "str"),
        ]
        rows = [
            [
                *(str(c.column), c.share, c.different, ", ".join(c.common)),
                "no" if c.unexpected else "yes",
                ", ".join(dict.fromkeys(c.twins.values())),
            ]
            for c in columns
        ]
        if not any(r[-1] for r in rows):
            cols, rows = cols[:-1], [r[:-1] for r in rows]
        note = "A column with many rare values keeps showing new ones. Those count as usual."
        if any(len(c.same) < len(c.twins) for c in columns):
            note += f" {MAY_DIFFER}"
        items = [B.item(str(c.column), c.share, flag=c.unexpected > 0) for c in columns[:20]]
        chart = B.bars("Share of rows with a new category", items, "pct", features=True)
        table = B.table("Unseen categories", cols, rows, note)
        return [chart, table] if len(items) > 1 else [table]

    @staticmethod
    def _gone(gone: list) -> list:
        if not gone:
            return []
        cols = [("Column", "feature"), ("Category", "str"), ("Share in the reference", "pct")]
        return [B.table("Categories that disappeared", cols, [list(g) for g in gone])]


class NewLabels(DriftCheck):
    name = "New labels"
    aka = "new label train test"
    weight = 8
    certain = True
    question = "Are there classes the reference never had?"
    advice = "Retrain with examples of this class, or route these rows elsewhere."
    requires = ("label", "reference_label", "classification")
    finds_rows = True
    labels = {
        "new_label_share": ("Share of rows with a new class", "pct"),
        "new_labels": ("New classes", "int"),
    }

    def default_conditions(self, found):
        return [
            Condition("new_label_share", eq(0), WARN),
            Condition("new_label_share", lte(0.005), FAIL),
        ]

    def measure(self, ctx):
        label, size = ctx.current.label, len(ctx.current)
        known = set(as_str(ctx.labelled("reference")[ctx.reference.label]))
        now = with_places(ctx.current.df[label])
        if now.empty:
            raise Unavailable("No row has a label")
        now = pd.Series(as_str(now), index=now.index, dtype=object)
        fresh = now[~now.isin(known)]
        counts = fresh.value_counts()
        metrics = {"new_label_share": len(fresh) / max(1, len(now)), "new_labels": len(counts)}
        cells = {label: marked(fresh.index, size)}
        return Measured(
            metrics, Rows.with_cells(size, cells) if len(counts) else None, classes=counts
        )

    def show(self, found):
        counts = found.classes
        if counts.empty:
            return Shown("No new classes.")
        items = [B.item(k, int(v)) for k, v in counts.head(20).items()]
        many = says(len(counts), "new class", "appear", "new classes")
        return Shown(
            f"{many}: {some([clip(k, 40) for k in counts.index], 3)}.",
            [B.bars("Rows per new class", items, "int")],
            rows="Rows with a new class",
        )

"""Data quality: what gives the label away."""

from __future__ import annotations

import re
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from pandas.api import types as pt

from ...calc.dates import seconds
from ...calc.kinds import DATE, NUM, TEXT
from ...calc.values import categories
from ...core import FAIL, WARN, Condition, Measured, Shown, lt
from ...data import Dataset
from ...display import blocks as B
from ...errors import Unavailable
from ...snippets import dropping
from ...wording import fmt_value
from ..shared.links import single_power
from .base import DataCheck


class _Power(NamedTuple):
    column: Any
    feature: Any  # what the column belongs to: a text has several, one per property
    aspect: str
    power: float


class LabelLeakage(DataCheck):
    """How well each feature predicts the label alone.

    A text is judged by numbers that describe it, such as its length. When some texts are there
    again and again, it is also judged by which text it is.
    """

    name = "Label leakage"
    aka = "feature label correlation, predictive power score, PPS"
    weight = 9
    question = "Can a single feature give the label away?"
    advice = (
        "Ask whether this feature is known at prediction time. If it is filled in after the "
        "outcome, remove it: the model will look excellent offline and fail in production."
    )
    requires = ("label",)
    labels = {"max_power": ("Strongest single-feature power", "pct")}
    OFTEN = 8  # rows with the same text, so that enough of them are there to learn from

    def default_conditions(self, found):
        return [
            Condition("max_power", lt(0.8), WARN),
            Condition("max_power", lt(0.95), FAIL),
        ]

    def measure(self, ctx):
        frames, ds = ctx.frames, ctx.current
        dates = {c: seconds(ds.df[c]) for c in ds.features if ctx.kinds[c] == DATE}
        texts = {c: ds.df[c] for c in ds.features if self._is_repeated(ctx, c)}
        more = pd.DataFrame({**dates, **texts}, index=ds.df.index)
        table = pd.concat([frames.of(), more], axis=1)
        table = table.loc[:, table.notna().any()]
        if table.empty:
            raise Unavailable("Needs a feature with values")
        kinds = {**frames.kinds, **dict.fromkeys(dates, NUM), **dict.fromkeys(texts, TEXT)}
        power, _ = single_power(ctx, table, kinds)
        ranked = [
            _Power(c, frames.base(c), frames.aspect(c), v)
            for c, v in sorted(power.items(), key=lambda t: -t[1])
        ]
        return Measured({"max_power": ranked[0].power}, columns=ranked)

    def _is_repeated(self, ctx, column) -> bool:
        """Whether it is a text that some rows with a label share."""
        if ctx.kinds[column] != TEXT:
            return False
        s = ctx.current.df[column][ctx.has_label()].dropna()
        return len(s) > 0 and categories(s).value_counts().iloc[0] >= self.OFTEN

    def show(self, found):
        top = found.columns
        chart = B.bars(
            "Predictive power of each feature alone",
            [B.item(str(c.column), c.power, flag=c.power >= 0.8) for c in top[:20]],
            "pct",
            line=0.8,
            line_label="review above",
            features=True,
            note="0% is no better than guessing and 100% is a perfect prediction. "
            "Measured by cross-validation.",
        )
        notes = {
            str(c.feature): [
                (
                    f"{c.aspect}Predicts {fmt_value(c.power, 'pct')} of the label alone",
                    c.power >= 0.8,
                )
            ]
            for c in reversed(top)
            if c.power >= 0.05
        }
        best = top[0]
        said = fmt_value(best.power, "pct")
        return Shown(
            f"{best.column} alone explains {said} of what there is to predict.",
            [chart],
            notes,
            fix=dropping(list(dict.fromkeys(c.feature for c in top if c.power >= 0.8))),
        )


POSITION = "row position"


class IdentifierLeakage(DataCheck):
    name = "ID or date leakage"
    aka = "identifier label correlation"
    weight = 9
    question = "Can the row's ID, date or position predict the label?"
    advice = (
        "Keep this column out of the features, and shuffle the rows or split by it. The "
        "label depends on how or when rows were collected."
    )
    requires = ("label",)
    labels = {"max_id_power": ("Strongest power of an ID, date or position", "pct")}

    def default_conditions(self, found):
        return [
            Condition("max_id_power", lt(0.2), WARN),
            Condition("max_id_power", lt(0.8), FAIL),
        ]

    def measure(self, ctx):
        table = self._as_numbers(ctx.current)
        power, error = single_power(ctx, table, dict.fromkeys(table, NUM))
        # With few rows, a position that says nothing can look strong.
        sure = {c: v if v > 2.5 * error[c] else 0.0 for c, v in power.items()}
        ranked = sorted(power, key=lambda c: (-sure[c], -power[c]))
        table = pd.DataFrame(
            {"power": [power[c] for c in ranked], "beyond_chance": [sure[c] for c in ranked]},
            index=ranked,
        )
        return Measured({"max_id_power": sure[ranked[0]]}, columns=table)

    def show(self, found):
        table = found.columns
        best, strength = table.index[0], found.metrics["max_id_power"]
        summary = "IDs, dates and position say nothing about the label."
        if strength >= 0.05:
            what = "The row position" if best == POSITION else f"The column {best}"
            summary = f"{what} predicts {fmt_value(strength, 'pct')} of the label."
        items = [B.item(c, v, flag=sure >= 0.2) for c, v, sure in table.itertuples()]
        return Shown(summary, [B.bars("Predictive power of IDs, dates and position", items, "pct")])

    @staticmethod
    def _as_numbers(ds: Dataset) -> pd.DataFrame:
        """The position, ID and date of every row."""
        out = pd.DataFrame({POSITION: np.arange(len(ds), dtype=float)}, index=ds.df.index)
        if ds.index is not None:
            s = ds.df[ds.index]
            if not pt.is_numeric_dtype(s):
                s = s.astype(object).map(lambda v: re.sub(r"\D", "", str(v))[-15:])
            ids = pd.to_numeric(s, errors="coerce")
            # A float has no room for the last digits of a long ID, which can be what tells.
            out[str(ds.index)] = ids if ids.dtype.kind in "iu" else ids.astype(float)
        if ds.datetime is not None:
            when = out[str(ds.datetime)] = seconds(ds.df[ds.datetime])
            dated = when.notna().mean() >= 0.95  # a few dates can't speak for all of the rows
            if dated and abs(when.corr(out[POSITION], method="spearman")) > 0.99:
                del out[POSITION]  # the rows are sorted by date, so this is the same once more
        return out.loc[:, out.notna().any()]

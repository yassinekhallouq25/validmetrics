"""Drift of the gaps: values that are missing now."""

from __future__ import annotations

import pandas as pd
from scipy import stats as sps

from ...calc.counts import gaps_in
from ...core import FAIL, WARN, Condition, Measured, Shown, lte
from ...display import blocks as B
from ...display.examples import Rows
from ...errors import Unavailable
from ...wording import fmt_value
from .base import DriftCheck


class NewMissingValues(DriftCheck):
    name = "New missing values"
    aka = "nulls, NaN, gaps"
    weight = 7
    certain = True
    question = "Do any columns have more missing values than before?"
    advice = (
        "Look for what broke on the way, such as a join, an export or a form field. A model that "
        "never saw these gaps can only guess what they mean."
    )
    finds_rows = True
    labels = {
        "max_rise": ("Biggest rise in missing values", "pct"),
        "columns_with_rise": ("Columns with more missing values", "int"),
        "missing": ("Missing share", "pct"),
    }
    SOME = 0.005  # from here on a rise is a problem. Chance is ruled out before (see ``_rise``)

    def default_conditions(self, found):
        return [
            Condition("max_rise", lte(self.SOME), WARN),
            Condition("max_rise", lte(0.1), FAIL),
        ]

    def measure(self, ctx):
        cols = ctx.shared_features
        if not cols:
            raise Unavailable("Needs a feature that both sides have")
        now, old = (gaps_in(ds.df[cols]) for ds in (ctx.current, ctx.reference))
        table = pd.DataFrame(
            {"before": old.mean(), "now": now.mean(), "rise": self._rise(now, old)}, index=cols
        )
        metrics = {
            "max_rise": float(table["rise"].max()),
            "columns_with_rise": int((table["rise"] > 0).sum()),
            **{f"missing.{c}": float(table["now"][c]) for c in cols},
            **{f"reference_missing.{c}": float(table["before"][c]) for c in cols},
        }
        # Those with the largest rise come first.
        table = table.sort_values("rise", ascending=False, kind="stable")
        more = {c: now[c].to_numpy() for c in table.index[table["rise"] > 0]}
        return Measured(metrics, Rows.with_cells(len(now), more) if more else None, shares=table)

    def show(self, found):
        table = found.shares[(found.shares["now"] > 0) | (found.shares["before"] > 0)]
        items = [
            B.item(str(c), now, ref=before, flag=rise > self.SOME)
            for c, before, now, rise in table.head(25).itertuples()
        ]
        chart = B.bars("Missing share, before and now", items, "pct", legend=True, features=True)
        said = {
            c: [fmt_value(v, "pct") for v in both]
            for c, *both in table[["before", "now"]].itertuples()
        }
        more = table["rise"][table["rise"] > 0]
        if more.empty:
            summary = "No column has more missing values than before."
            if (table["now"] > table["before"]).any():
                summary = "Some columns have a few more gaps, but no more than chance explains."
            return Shown(summary, [chart] if items else [])
        top = more.index[0]
        summary = "{} went from {} to {} missing.".format(top, *said[top])
        if len(more) > 1:
            summary = f"{len(more)} columns have more missing values than before. " + summary
        notes = {
            str(c): [("Missing values went from {} to {}".format(*said[c]), rise > self.SOME)]
            for c, rise in more.items()
        }
        return Shown(summary, [chart], notes, rows="Rows with a gap")

    @staticmethod
    def _rise(now: pd.DataFrame, old: pd.DataFrame) -> pd.Series:
        """How much the missing share of each column grew, or 0 where chance can explain it."""
        n, k, every = len(now), now.sum(), now.sum() + old.sum()
        luck = sps.hypergeom.sf(k - 1, n + len(old), every, n)
        rise = now.mean() - old.mean()
        return rise.where((rise > 0) & (luck < 0.01 / len(k)), 0.0)

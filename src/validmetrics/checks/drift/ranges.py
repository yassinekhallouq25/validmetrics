"""Drift of numbers: those outside the range that the reference had."""

from __future__ import annotations

import numpy as np
from scipy import stats as sps

from ...calc.kinds import NUM
from ...calc.ranges import plausible_range
from ...calc.values import counted_from, float_type, long_start, rounding
from ...core import FAIL, WARN, Condition, Coverage, Measured, Shown, eq, lte
from ...display.examples import Rows
from ...errors import Unavailable
from ...wording import fmt_ends, fmt_value, says
from ..shared.outside import Outside, far_values, outside_charts
from .base import DriftCheck


class OutOfRange(DriftCheck):
    name = "Out-of-range values"
    question = "Do numbers fall outside the range the reference had?"
    advice = "Check units and typing errors first, then decide whether to cap, reject or retrain."
    finds_rows = True
    labels = {
        "far_values": ("Values far outside the known range", "int"),
        "max_outside_share": ("Highest share of values outside, beyond chance", "pct"),
        "outside_values": ("All values outside the known range", "int"),
        "affected_columns": ("Columns affected", "int"),
    }
    FEW = 20  # values say nothing about a range

    def default_conditions(self, found):
        return [
            Condition("far_values", eq(0), WARN),
            Condition("max_outside_share", lte(0.005), WARN),
            Condition("max_outside_share", lte(0.1), FAIL),
        ]

    def is_certain(self, found):
        """Many values that are far off, such as cents for euros. A few degrees more in summer
        leave the range too, and that is no broken data."""
        return any(r.share * r.far / r.values > 0.1 for r in found.outside)

    def measure(self, ctx):
        cols = ctx.features_of(NUM)
        if not cols:
            raise Unavailable("Needs a numeric feature")
        outside, odd = [], []  # odd: the columns where chance doesn't explain it
        cells, behind, left_out = {}, {}, {}
        for c in cols:
            sides = ctx.reference.df[c], ctx.current.df[c]
            start = long_start(*sides)
            old, now = (counted_from(s, start) for s in sides)
            old = old[np.isfinite(old)]
            size = int(np.isfinite(now).sum())
            if len(old) < self.FEW or not size:
                few = f"fewer than {self.FEW} values in the reference"
                left_out[c] = few if size else "no values in the current data"
                continue
            lo, hi = old.min(), old.max()
            room = max(rounding([lo, hi], float_type(sides[0])))  # 100.00000000000001 is 100
            hit = (now < lo - room) | (now > hi + room)
            if not hit.any():
                continue
            low, high = plausible_range(old, size)
            far = hit & ((now < low) | (now > high))
            if lo + start >= 0:  # -34 among ages is a sign too many, however close it is to 0
                far |= now + start < -max(0.0, float(np.quantile(old, 0.25)) + start) - room
            # A few values fall outside any finite sample's range. For unchanged data, how many do
            # follows a beta-binomial distribution, whatever the shape of the data.
            luck = sps.betabinom.sf(hit.sum() - 1, size, 2, len(old) - 1) >= 0.01 / len(cols)
            outside.append(Outside.of(c, now + start, hit, far, lo + start, hi + start))
            cells[c] = hit
            if far.any() or not luck:
                odd.append(outside[-1])
                behind[c] = far if luck else hit
        metrics = {
            "far_values": sum(r.far for r in outside),
            "max_outside_share": max((r.share for r in odd), default=0.0),
            "outside_values": sum(r.values for r in outside),
            "affected_columns": len(odd),
        }
        rows = Rows.with_cells(len(ctx.current), behind or cells) if outside else None
        coverage = Coverage("feature", len(cols) - len(left_out), left_out)
        return Measured(metrics, rows, coverage, outside=outside, beyond_chance=odd)

    def show(self, found):
        if not found.outside:
            return Shown("Numbers stay within the range of the reference.")
        odd = found.beyond_chance
        shown = sorted(odd or found.outside, key=lambda r: -r.share)
        return Shown(
            self._summary(shown, found.metrics),
            outside_charts("Share of values outside the known range", shown, "Known", 0.1),
            {r.column: [(self._note(r), True)] for r in odd},
            rows="Rows outside the known range",
        )

    @staticmethod
    def _summary(shown: list, metrics: dict) -> str:
        if metrics["far_values"]:
            return far_values(shown, "outside the known range")
        if metrics["affected_columns"]:
            many = says(len(shown), "column", "leave")
            return f"{many} the range of the reference. The most affected is {shown[0].column}."
        many = says(metrics["outside_values"], "value", "lie")
        return f"{many} just outside the known range, which is normal for data of this size."

    @staticmethod
    def _note(r: Outside) -> str:
        """What the page of the feature says."""
        many = says(r.far, "value", "lie") + " far"
        if not r.far:
            many = f"{fmt_value(r.share, 'pct')} of values lie"
        span = " to ".join(fmt_ends([r.low, r.high], r.high - r.low))
        return f"{many} outside the known range of {span}"

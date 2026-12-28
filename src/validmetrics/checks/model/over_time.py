"""When does the model do worse? Quality from the first rows to the last."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy import stats as sps

from ...calc.dates import along, names_of_periods, timestamps
from ...core import FAIL, WARN, Condition, Coverage, Measured, Shown, lt
from ...display import blocks as B
from ...errors import Unavailable
from ...wording import fmt_value, in_points, not_counted
from .base import ModelCheck
from .per_row import each_row, yardstick
from .scoring import if_there, rows_used


class QualityOverTime(ModelCheck):
    """``cost`` follows what mistakes cost, instead of how many are made."""

    name = "Quality over time"
    aka = "performance over time"
    weight = 6
    question = "Does quality hold up from the first rows to the last?"
    advice = (
        "A steady decline means the model is ageing. Retrain on recent data, and set up regular "
        "retraining if it keeps happening."
    )
    requires = ("datetime", "label", "predictions")
    labels = {
        "decline": ("Fitted loss of quality, relative to the average", "pct"),
        "lowest_period": ("Weakest period", "num"),
        "first_period": ("First period", "num"),
        "last_period": ("Last period", "num"),
        "change": ("Last period minus the first", "num"),
        "relative_change": ("Last period minus the first, relative to it", "pct"),
        "trend": ("Fitted change from start to end", "num"),
    }

    def __init__(self, periods: int = 12, min_rows: int = 20, cost: Optional[Callable] = None):
        super().__init__()
        self.periods, self.min_rows, self.cost = periods, min_rows, cost

    def default_conditions(self, found):
        return [Condition("decline", lt(0.1), WARN), Condition("decline", lt(0.25), FAIL)]

    def measure(self, ctx):
        stick, values = yardstick(ctx, self.cost), each_row(ctx, self.cost)
        when = timestamps(ctx.current.df[ctx.current.datetime][ctx.predictions.kept()])
        dated = when.notna().to_numpy()
        when, values = when[dated], values[dated]
        if len(values) < 3 * self.min_rows or when.nunique() < 3:
            raise Unavailable(f"Needs at least {3 * self.min_rows} dated rows")
        first, last = when.min(), when.max()
        t = along(when, first, last)
        code = np.minimum((t * self.periods).astype(int), self.periods - 1)
        rows = np.bincount(code, minlength=self.periods)
        used = np.flatnonzero(rows >= self.min_rows)
        if len(used) < 2:
            raise Unavailable("Too few rows per period")
        starts = names_of_periods(first, last, self.periods)
        few = f"fewer than {self.min_rows} rows, which only count for the trend"
        left_out = {start: few for start, n in zip(starts, rows) if 0 < n < self.min_rows}

        def average(v: np.ndarray) -> list:
            return [[i, float(v[code == k].mean())] for i, k in enumerate(used)]

        points, s, before = average(values), ctx.predictions.scored(), None
        i, weakest = (min if stick.is_share else max)(points, key=lambda p: p[1])
        if if_there(ctx.predictions.scored) is not None:
            before = float(each_row(ctx, self.cost, "reference").mean())
        both = {"Predicted": s.pred, "Actual": s.y} if ctx.task == "regression" else {}
        (_, start), (_, end) = points[0], points[-1]
        trend, decline = self._fitted(t, values, stick.is_share)
        return Measured(
            {
                "decline": decline,
                "lowest_period": weakest,
                "first_period": start,
                "last_period": end,
                "change": end - start,
                "relative_change": (end - start) / start if start else None,
                "trend": trend,
                **rows_used(ctx, len(values)),
                "charted_rows": int(rows[used].sum()),
            },
            coverage=Coverage("period", len(used), left_out),
            no_value={"relative_change": "the first period is at zero"},
            stick=stick,
            points=points,
            periods=[starts[k] for k in used],
            weakest=starts[used[i]],
            before=before,
            averages={name: average(v[dated]) for name, v in both.items()},
            no_date=int((~dated).sum()),
        )

    @staticmethod
    def _fitted(t, values, as_share: bool) -> tuple:
        """(how far a straight line goes from start to end, how much worse that is as a share of the
        average). The second is 0 when chance could explain the line.

        It goes through single rows, so it does not depend on how periods are cut. A line can leave
        the scale, and a share of right answers can't: it ends at 0% and at 100%.
        """
        fit, overall = sps.linregress(t, values), float(values.mean())
        ends = np.clip([fit.intercept, fit.intercept + fit.slope], 0, 1 if as_share else None)
        trend, worse = float(ends[1] - ends[0]), -fit.slope if as_share else fit.slope
        if not overall or not fit.pvalue < 0.01:
            return trend, 0.0
        lost = max(0.0, float(worse / overall))
        return trend, min(1.0, lost) if as_share else lost

    def show(self, found):
        (word, fmt, _), points = found.stick, found.points
        series = [{"role": "current", "points": points}]
        if found.before is not None:
            flat = [[0, found.before], [len(points) - 1, found.before]]
            name = f"{found.names.of('reference')} average"
            series.append({"name": name, "role": "reference", "points": flat})
        lowest = fmt_value(found.metrics["lowest_period"], fmt)
        weakest = f"The weakest period starts {found.weakest}, at {lowest}."
        blocks = [B.line(f"{word} by period", series, y_fmt=fmt, x_labels=found.periods)]
        if found.averages:
            lines = [
                {"name": name, "role": role, "points": average}
                for role, (name, average) in zip(("current", "reference"), found.averages.items())
            ]
            title = "Predicted and actual over time"
            blocks.append(B.line(title, lines, x_labels=found.periods))
        lacks = {"prediction": found.metrics["missing_predictions"], "date": found.no_date}
        lost = [not_counted(n, what) for what, n in lacks.items()]
        return Shown([self._went(found), weakest, *lost], blocks)

    @staticmethod
    def _went(found) -> str:
        """What happened between the first and the last period, when a trend is sure."""
        (word, fmt, as_share), metrics = found.stick, found.metrics
        start, end, change = (metrics[k] for k in ("first_period", "last_period", "change"))
        if not metrics["decline"]:
            return f"{word} shows no steady decline."
        if change >= 0 if as_share else change <= 0:  # these two are no worse, but the others are
            by = in_points(metrics["trend"]) if as_share else fmt_value(abs(metrics["trend"]), fmt)
            return f"{word} gets worse over time, by {by} along a line fitted to all rows."
        ends = f"{fmt_value(start, fmt)} in the first period and {fmt_value(end, fmt)} in the last"
        more = f"{in_points(change)} less"
        if not as_share:
            more = f"{fmt_value(change / start, 'pct') if start else fmt_value(change, fmt)} more"
        return f"{word} gets worse over time: {ends}, which is {more}."

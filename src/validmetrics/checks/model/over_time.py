"""When does the model do worse? Quality from the first rows to the last."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy import stats as sps

from ...calc.dates import name_of_period, timestamps
from ...core import FAIL, WARN, Condition, Coverage, Measured, Shown, lt
from ...display import blocks as B
from ...errors import Unavailable
from ...wording import fmt_value, not_counted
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
        "decline": ("Quality lost from start to end", "pct"),
        "lowest_period": ("Weakest period", "num"),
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
        first, span = when.min(), when.max() - when.min()
        t = ((when - first) / span).to_numpy(dtype=float)  # 0 at the first row and 1 at the last
        code = np.minimum((t * self.periods).astype(int), self.periods - 1)
        rows = np.bincount(code, minlength=self.periods)
        used = np.flatnonzero(rows >= self.min_rows)
        if len(used) < 2:
            raise Unavailable("Too few rows per period")
        days = name_of_period(first, first + span, self.periods)
        starts = [(first + span * k / self.periods).strftime(days) for k in range(self.periods)]
        left_out = {
            start: f"fewer than {self.min_rows} rows"
            for start, n in zip(starts, rows)
            if 0 < n < self.min_rows
        }

        def average(v: np.ndarray) -> list:
            return [[i, float(v[code == k].mean())] for i, k in enumerate(used)]

        points, s, before = average(values), ctx.predictions.scored(), None
        i, weakest = (min if stick.is_share else max)(points, key=lambda p: p[1])
        if if_there(ctx.predictions.scored) is not None:
            before = float(each_row(ctx, self.cost, "reference").mean())
        both = {"Predicted": s.pred, "Actual": s.y} if ctx.task == "regression" else {}
        decline = self._decline(t, values, stick.is_share)
        return Measured(
            {"decline": decline, "lowest_period": weakest, **rows_used(ctx, rows[used].sum())},
            coverage=Coverage("period", len(used), left_out),
            stick=stick,
            points=points,
            periods=[starts[k] for k in used],
            weakest=starts[used[i]],
            before=before,
            averages={name: average(v[dated]) for name, v in both.items()},
            no_date=int((~dated).sum()),
        )

    @staticmethod
    def _decline(t, values, as_share: bool) -> float:
        """Share of the average lost from start to end, or 0 when chance could explain the trend.

        Measured on single rows, so it does not depend on how periods are cut.
        """
        fit, overall = sps.linregress(t, values), float(values.mean())
        if not overall or not fit.pvalue < 0.01:
            return 0.0
        return float(max(0.0, (-fit.slope if as_share else fit.slope) / overall))

    def show(self, found):
        (word, fmt, _), points = found.stick, found.points
        series = [{"role": "current", "points": points}]
        if found.before is not None:
            flat = [[0, found.before], [len(points) - 1, found.before]]
            name = f"{found.names.of('reference')} average"
            series.append({"name": name, "role": "reference", "points": flat})
        decline, lowest = found.metrics["decline"], found.metrics["lowest_period"]
        summary = f"{word} shows no steady decline."
        if decline:
            summary = f"{word} gets worse by {fmt_value(decline, 'pct')} from start to end."
        summary += f" The weakest period starts {found.weakest}, at {fmt_value(lowest, fmt)}."
        blocks = [B.line(f"{word} by period", series, y_fmt=fmt, x_labels=found.periods)]
        if found.averages:
            lines = [
                {"name": name, "role": role, "points": average}
                for role, (name, average) in zip(("current", "reference"), found.averages.items())
            ]
            title = "Predicted and actual over time"
            blocks.append(B.line(title, lines, x_labels=found.periods))
        return Shown([summary, not_counted(found.no_date, "date")], blocks)

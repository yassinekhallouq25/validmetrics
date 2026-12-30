"""How good are predicted numbers, and which way are they wrong?"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats as sps

from ...calc.counts import histogram
from ...calc.kinds import NUM
from ...calc.scores import regression_scores
from ...calc.segments import find_segments
from ...calc.values import near_one
from ...core import FAIL, WARN, Condition, Measured, Shown, gte, lt, lte, no_worse_than_reference
from ...data.predictions import NEARLY_ALL
from ...display import blocks as B
from ...display.examples import Rows, as_table, marked, spread_out, take
from ...wording import fmt_value, not_counted, plural
from ..shared.heart import knows_by_heart
from .base import ModelCheck
from .scoring import QualityCheck, if_there, of_few_rows, rows_used, true_and_predicted

_NEEDS = ("label", "predictions", "regression")
DOTS = 400  # of each dataset, at most
GROUP = 10  # rows at least in each of ten groups by size


class RegressionQuality(QualityCheck):
    name = "Prediction quality"
    aka = "train test single dataset performance, predicted vs true, MAE, metrics"
    requires = _NEEDS
    headline = ("rmse", "mae", "wape", "mape", "r2", "max_error")
    goal = ("rmse", lte)
    labels = {
        "rmse": ("RMSE", "num"),
        "mae": ("Mean absolute error", "num"),
        "r2": ("R²", "num"),
        "bias": ("Average bias", "num"),
        "wape": ("All errors as a share of all amounts", "pct"),
        "mape": ("Mean absolute percentage error", "pct"),
        "max_error": ("Largest error", "num"),
        "median_error": ("Median error", "num"),
    }

    def default_conditions(self, found):
        warn = no_worse_than_reference(0.1, higher_is_better=False)
        fail = no_worse_than_reference(0.3, higher_is_better=False, errors=3.5)
        limits = [Condition("rmse", warn, WARN), Condition("rmse", fail, FAIL)]
        # When you set your own limit, a reference with few predictions is no reason to complain.
        told = (found.metrics.get("reference_prediction_coverage") or 0) >= NEARLY_ALL
        if told or not self._has_limit_on("rmse"):
            # A few huge errors decide the RMSE, and can hide that all others got larger.
            limits += [Condition("mae", warn, WARN), Condition("mae", fail, FAIL)]
        limits = self._no_fail_by_heart(found, limits)
        for side in self._sides_of_mape(found):
            limits.append(Condition(f"{side}mape_coverage", gte(1), WARN))
        return limits + self._on_most_rows(found, limits)

    def _sides_of_mape(self, found) -> list:
        """Where a limit of yours needs the MAPE: here, on the reference, or on both to compare."""
        limits = [c.op for c in self._custom if c.metric == "mape"]
        there = any(c.metric == "reference_mape" for c in self._custom)
        there |= any(op.needs_reference(found.metrics, "mape") for op in limits)
        there &= "reference_mape" in found.metrics
        return [""] * bool(limits) + ["reference_"] * there

    def measure(self, ctx):
        s, r = ctx.predictions.scored(), if_there(ctx.predictions.scored)
        now = regression_scores(s, self.scorers)
        old = None if r is None else regression_scores(r, self.scorers)
        if old:
            for k in ("noise.rmse", "noise.mae"):
                same = now.get(k, 0.0) * np.sqrt(len(s.y) / len(r.y))
                old[k] = of_few_rows(old.get(k, 0.0), len(r.y), same)
        order = np.argsort(s.y, kind="stable")
        groups = [g for g in np.array_split(order, min(10, len(order))) if len(g)]
        dots = {}
        if ctx.examples:  # they are rows of your data
            for side, one in (("reference", r), ("current", s)):
                if one is not None:
                    some = np.random.default_rng(ctx.seed).permutation(len(one.y))[:DOTS]
                    dots[side] = np.column_stack([v[some] for v in one.as_given()])
        return Measured(
            self._of_both(ctx, now, old),
            basis=plural(len(s.y), "row"),
            no_value={
                **dict.fromkeys(("mape", "wape"), "all scored targets are zero"),
                **self._no_value(now),
            },
            compared=old is not None,
            by_heart=old is not None and knows_by_heart(ctx),
            unsaid=old is not None and ctx.reference.trained_on is None,
            no_amount=int((ctx.current.df[ctx.label].notna() & ~ctx.has_label()).sum()),
            average=[[float(v[g].mean() + s.start) for v in (s.y, s.pred)] for g in groups],
            dots=dots,
            in_a_sample=len(s.y) > DOTS,
        )

    def show(self, found):
        summary = f"RMSE is {fmt_value(found.metrics['rmse'])}"
        if found.compared:
            summary += f", against {fmt_value(found.metrics['reference_rmse'])} on the reference"
        sides = dict.fromkeys(["", *self._sides_of_mape(found)])
        return Shown(
            [
                f"{summary}.",
                *(self._about_mape(found.metrics, side) for side in sides),
                *self._about_gaps(found),
                not_counted(found.no_amount, "finite number as a label"),
                *self._about_reference(found),
                *self._about_yours(found),
            ],
            [self._tiles(found), self._against_truth(found)],
        )

    @staticmethod
    def _about_mape(metrics: dict, side: str) -> str:
        """How many rows the MAPE of one side rests on, when many of them have none."""
        rows, lost = (int(metrics[side + k]) for k in ("evaluated_rows", "mape_excluded_rows"))
        if lost <= rows / 20:
            return ""
        said = f"{'On the reference, the' if side else 'The'} MAPE rests on {rows - lost:,} of "
        return f"{said}{plural(rows, 'row')}, because nothing is a percentage of 0."

    @staticmethod
    def _against_truth(found) -> dict:
        """One dot per row, for some of them, and the average prediction over the true value."""
        axes = ("Predicted against actual", ("Actual", "Predicted"))
        line = {"name": "Average prediction", "role": "current", "points": found.average}
        if not found.dots:
            return B.line(axes[0], [line], *axes[1], diagonal=True)
        series = [{"role": side, "points": points} for side, points in found.dots.items()]
        series.append({**line, "line": True})
        note = "On the dashed line, a prediction is exactly right."
        if found.in_a_sample:
            note += f" Shows {DOTS} random rows of each dataset."
        return B.points(axes[0], series, *axes[1], diagonal=True, note=note)


def _by_size(s) -> list:
    """[average prediction, average error] for ten groups of rows, by the size of the prediction.
    A good model has about 0 in each. One that plays safe is too high for some and too low for
    others, and its average hides that."""
    said = np.asarray(s.as_given()[1], dtype=float)
    order = np.argsort(s.pred, kind="stable")
    groups = [g for g in np.array_split(order, 10) if len(g) >= GROUP]
    return [[float(said[g].mean()), float((s.pred - s.y)[g].mean())] for g in groups]


def _lean_by_size(s) -> Optional[float]:
    """How far the average errors of these groups are from the overall one, as a share of the
    typical error. 0 as long as chance could explain it."""
    (err,), _ = near_one(s.pred - s.y)
    typical = np.abs(err).mean()
    if len(err) < 10 * GROUP:
        return None
    if not typical > 0:
        return 0.0
    groups = np.array_split(np.argsort(s.pred, kind="stable"), 10)
    off = np.array([err[g].mean() for g in groups]) - err.mean()
    luck = np.array([err[g].std(ddof=1) / np.sqrt(len(g)) for g in groups])
    gap, chance = np.abs(off).mean(), 0.8 * luck.mean()  # 0.8 is the average size of such luck
    sure = gap > chance + 2.33 * 0.6 * np.sqrt((luck**2).sum()) / 10
    return float(max(0.0, gap - chance) / typical) if sure else 0.0


class RegressionErrors(ModelCheck):
    name = "Error distribution"
    aka = "regression error distribution, systematic error, residuals, residual plot, bias"
    question = "Are the errors centred on zero, or does the model lean one way?"
    advice = (
        "Compare with the weak segments to see where the model leans. A trend that it "
        "doesn't know, such as rising prices, is a common reason."
    )
    requires = _NEEDS
    labels = {
        "confirmed_relative_bias": ("Bias relative to typical error, beyond chance", "pct"),
        "lean_by_size": ("Lean between small and large predictions, beyond chance", "pct"),
        "bias_p_value": ("Bias p-value", "num"),
        "relative_bias": ("Bias relative to typical error", "pct"),
        "bias": ("Average bias", "num"),
        "heavy_tails": ("Heaviness of tails (kurtosis)", "num"),
        "lean_is_real": ("Chance of this lean without a real one", "num"),
    }

    def default_conditions(self, found):
        limits = [Condition("confirmed_relative_bias", lt(0.3), WARN)]
        if any(c.metric == "relative_bias" for c in self._custom):
            limits = []
        if found.metrics.get("lean_by_size") is not None:
            limits.append(Condition("lean_by_size", lt(0.3), WARN))
        return limits + self._on_most_rows(found, limits)

    def measure(self, ctx):
        s, r = ctx.predictions.scored(), if_there(ctx.predictions.scored)
        err = s.pred - s.y
        (near,), power = near_one(err)
        typical, bias = float(np.abs(near).mean()), float(near.mean())
        spread = near.std(ddof=1) if len(err) > 1 else 0.0
        if not spread > 1e-9 * np.abs(near).max():  # the same error everywhere, up to rounding
            spread = 0.0
        if len(err) == 1:  # one row tells how wrong it is, and not how much that varies
            chance = None
        elif spread:
            chance = float(2 * sps.norm.sf(abs(bias) / (spread / np.sqrt(len(err)))))
        else:
            chance = float(bias == 0)
        sure = chance is not None and chance < 0.01
        lean = abs(bias) / typical if typical else 0.0
        alone = "one row can't tell what chance explains"
        untold = ("confirmed_relative_bias", "bias_p_value", "lean_is_real")
        before = None if r is None else pd.Series(r.pred - r.y)
        return Measured(
            {
                "relative_bias": lean,
                "confirmed_relative_bias": None if chance is None else lean if sure else 0.0,
                "lean_by_size": _lean_by_size(s),
                "bias_p_value": chance,
                "bias": float(np.ldexp(bias, power)),
                "lean_is_real": chance,
                "heavy_tails": float(sps.kurtosis(near)) if len(err) > 3 and spread else None,
                **rows_used(ctx),
            },
            no_value={
                "lean_by_size": f"fewer than {10 * GROUP} rows have a label and a prediction",
                **(dict.fromkeys(untold, alone) if chance is None else {}),
            },
            sure=sure,
            alone=chance is None,
            shares=histogram(pd.Series(err), before, NUM),
            by_size={
                side: _by_size(one) for side, one in (("current", s), ("reference", r)) if one
            },
            groups=self._leaning_groups(ctx, err),
            largest=self._largest(ctx, err) if ctx.examples else {},
        )

    @staticmethod
    def _leaning_groups(ctx, err) -> dict:
        """Groups of rows where predictions are mostly too high, and mostly too low."""
        names = ctx.frames.columns()
        if len(err) < 200 or not names:
            return {}
        pick = np.random.default_rng(ctx.seed).permutation(len(err))[:20000]
        frame = ctx.frames.of()[ctx.predictions.kept()][names].iloc[pick]
        out = {}
        for side, sign in (("Too high", 1), ("Too low", -1)):
            found, _ = find_segments(frame, ctx.frames.kinds, sign * err[pick], ctx.seed)
            out[side] = [q for q in found if q.sure and q.value > 0]
        return {side: groups for side, groups in out.items() if groups}

    @staticmethod
    def _largest(ctx, err) -> dict:
        """The eight worst rows in each direction."""
        size, places = len(ctx.current), np.flatnonzero(ctx.predictions.kept())
        beside = {**true_and_predicted(ctx), "Error": spread_out(err, places, size)}
        order = np.argsort(err, kind="stable")
        return {
            side: take(
                ctx.current,
                Rows(marked(worst, size), hidden=[ctx.label], beside=beside, order=worst, limit=8),
            )
            for side, worst in (
                ("Too high", places[order[err[order] > 0][::-1][:8]]),
                ("Too low", places[order[err[order] < 0][:8]]),
            )
            if len(worst)
        }

    def show(self, found):
        bias = found.metrics["bias"]
        way = "too high" if bias > 0 else "too low"
        summary = f"Predictions are {fmt_value(abs(bias))} {way} on average"
        summary += "." if found.sure or found.alone else ", which is within chance."
        if bias == 0:
            summary = "Average prediction error is zero."
        if found.alone:
            summary += " That is a single row, which can't tell whether the model leans that way."
        lean = found.metrics["lean_by_size"]
        if lean is not None and lean >= 0.3:
            points = found.by_size["current"]
            low, high = points[0][1], points[-1][1]
            if low > 0 > high:
                summary += " It plays safe: small predictions are too high, by "
                summary += f"{fmt_value(low)} in the lowest tenth, and large ones too low, by "
                summary += f"{fmt_value(-high)} in the highest."
            else:
                summary += " How far they are off depends on how large they are."
        note = (
            "Average distance from the true value, on rows that played no part in finding the "
            "group."
        )
        views = []
        for side, groups in found.groups.items():
            items = [
                B.item(
                    q.rule,
                    q.value,
                    low=max(0.0, q.value - 1.96 * q.error),
                    high=q.value + 1.96 * q.error,
                )
                for q in groups
            ]
            views.append({"name": side, "blocks": [B.bars("", items, "num", note=note)]})
        blocks = [B.dist("Errors: prediction minus true value", found.shares)]
        lines = [{"role": side, "points": p} for side, p in found.by_size.items() if len(p) > 2]
        if lines:
            axes = "Prediction", "Average error, below 0 where predictions are too low"
            blocks.append(B.line("Average error, from small to large predictions", lines, *axes))
        if views:
            blocks.append(B.tabs("Groups where predictions lean one way", views))
        if found.largest:
            views = [
                {"name": side, "blocks": [as_table(taken, "")]}
                for side, taken in found.largest.items()
            ]
            blocks.append(B.tabs("Largest errors", views))
        return Shown([summary, *self._about_gaps(found)], blocks)

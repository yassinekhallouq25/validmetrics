"""Drift of distributions, one column at a time: features, the label, the prediction."""

from __future__ import annotations

import math
from typing import NamedTuple, Optional

import pandas as pd

from ...calc.counts import histogram
from ...calc.describe import move_of_average, statistics
from ...calc.drift import Drift, class_change, measure_drift
from ...calc.kinds import CAT, DATE, NUM
from ...calc.values import as_str
from ...core import FAIL, WARN, Condition, Coverage, Measured, Shown, eq, gte, lt
from ...data.dataset import as_names
from ...data.predictions import NEARLY_ALL
from ...display import blocks as B
from ...errors import Unavailable
from ...wording import fmt_value, not_counted, plural, small
from ..shared.heart import BY_HEART, GUESS, NOT_SAID, knows_by_heart
from ..shared.statistics import StatisticsCheck
from .base import SIDES, DriftCheck

ADVICE = (
    "Confirm the source of the shift first: a pipeline change needs a fix, a real change in the "
    "world needs fresh labels and probably retraining."
)


class _Column(NamedTuple):
    column: str
    feature: str  # what the column belongs to: a text has several, one per property
    aspect: str
    drift: Drift
    shares: dict  # the distribution, before and now


class FeatureDrift(DriftCheck):
    name = "Feature drift"
    aka = "train test feature drift, data drift, covariate shift"
    weight = 6
    question = "Which features no longer look like the reference?"
    advice = ADVICE
    labels = {
        "drifted_share": ("Share of drifted features", "pct"),
        "drifted_features": ("Drifted features", "int"),
        "drifted_importance": ("Drifted part of what the model relies on", "pct"),
        "strength": ("Drift strength", "num"),
    }

    def __init__(self, method="auto", threshold=None, columns=None, importance=None):
        """method: 'auto', a name from ``calc.drift.METHODS``, a function of (reference, current),
        or a dict such as {'num': 'psi', 'cat': 'js'}.

        threshold: from where on a column has drifted, a distance or the p-value of a test.

        columns: the features to look at, the same as ``.only(*columns)``.

        importance: {feature: how much the model relies on it}. Then the check fails when what
        drifted matters to the model, and no longer by the number of features. ``Reference`` works
        it out.
        """
        super().__init__()
        self.importance = {str(c): max(float(v), 0.0) for c, v in (importance or {}).items()}
        self.method, self.threshold = method, threshold
        self.only(*as_names(columns))

    def default_conditions(self, found):
        judged = "drifted_importance" if "drifted_importance" in found.metrics else "drifted_share"
        return [Condition("drifted_features", eq(0), WARN), Condition(judged, lt(0.3), FAIL)]

    def measure(self, ctx):
        frames, columns = ctx.frames, []
        ref, cur, names = frames.of("reference"), frames.of("current"), frames.columns()
        left_out = {str(c): "a date" for c in ctx.features_of(DATE)}
        for c in names:  # a text feature has several columns, one per descriptor
            kind = frames.kinds[c]
            try:
                d = measure_drift(
                    ref[c], cur[c], kind, self.method, self.threshold, comparisons=len(names)
                )
            except Unavailable as why:
                left_out[str(frames.base(c))] = str(why)
                continue
            d = d.beyond(self.usual.get(f"strength.{c}", (0, 1))[1])
            shares = histogram(cur[c], ref[c], kind)
            columns.append(_Column(str(c), str(frames.base(c)), frames.aspect(c), d, shares))
        tested = {c.feature for c in columns}
        left_out = {c: why for c, why in left_out.items() if c not in tested}
        coverage = Coverage("feature", len(tested), left_out)
        columns.sort(key=lambda c: -min(c.drift.strength, 99.0))
        drifted = {c.feature for c in columns if c.drift.drifted}
        metrics = {
            "drifted_share": len(drifted) / len(tested),
            "drifted_features": len(drifted),
            "tested_features": len(tested),
        }
        metrics.update({f"strength.{c.column}": min(c.drift.strength, 99.0) for c in columns})
        known = sum(v for c, v in self.importance.items() if c in tested)
        if known:
            metrics["drifted_importance"] = sum(self.importance.get(c, 0) for c in drifted) / known
        return Measured(metrics, coverage=coverage, columns=columns)

    def show(self, found):
        n, metrics = found.metrics["drifted_features"], found.metrics
        summary = f"{n} of {plural(metrics['tested_features'], 'feature')} drifted."
        if n:
            summary += f" The strongest is {found.columns[0].column}."
        if n and "drifted_importance" in metrics:
            part = fmt_value(metrics["drifted_importance"], "pct")
            summary += f" That is {part} of what the model relies on."
        chart = B.explorer(
            "Distributions, strongest drift first",
            [self._entry(c) for c in found.columns[:60]],
            "Strength is relative to the threshold: at 1× and above, the feature counts as "
            "drifted.",
        )
        notes = {
            c.feature: [
                (f"{c.aspect}Drift at {fmt_value(min(c.drift.strength, 99.0))}× the limit", True)
            ]
            for c in reversed(found.columns)
            if c.drift.drifted
        }
        return Shown(summary, [chart], notes)

    @staticmethod
    def _entry(c: _Column) -> dict:
        """One entry of the ``explorer`` block."""
        d, p = c.drift, None
        if d.p_value is not None:
            p = "p < 0.001" if d.p_value < 0.001 else f"p = {d.p_value:.3f}"
        return {
            "name": c.column,
            "strength": min(d.strength, 99.0),
            "flag": d.drifted,
            "score": d.score,
            "method": d.title,
            "test": d.is_test,
            "p": p,
            "threshold": d.threshold,
            "data": c.shares,
            "feature": c.feature,
            "aspect": c.aspect,
        }


class _SingleDrift(DriftCheck):
    """Shared by the checks on one column: the label or the prediction."""

    advice = ADVICE
    labels = {
        "strength": ("Drift strength", "num"),
        "score": ("Drift score", "num"),
        "class_change": ("Largest change of one class, as a factor", "num"),
    }
    what = share = ""  # the column in words, and how a row gets one of its classes

    def __init__(self, method="auto", threshold=None):
        super().__init__()
        self.method, self.threshold = method, threshold

    def _sides(self, ctx) -> list:
        """The column in the reference and in the current data."""
        raise NotImplementedError

    def _probabilities(self, ctx) -> Optional[tuple]:
        """(what they are, reference, current), when there are some. They say more than classes."""
        return None

    def default_conditions(self, found):
        limits = [Condition("strength", lt(1), WARN), Condition("strength", lt(2), FAIL)]
        # A method you name decides alone.
        if self.method == "auto" and "class_change" in found.metrics:
            limits.append(Condition("class_change", lt(2), WARN))
        return limits

    def measure(self, ctx):
        sides, classify = self._sides(ctx), ctx.task == "classification"
        found = self._probabilities(ctx)
        what, ref, cur = found or (self.what, *sides)
        kind = CAT if classify and not found else NUM
        d = measure_drift(ref, cur, kind, self.method, self.threshold)
        metrics = {"score": d.score, "strength": d.strength}
        change = class_change(*sides) if classify else None
        if classify:
            metrics["class_change"] = change.factor if change else 1.0
        return Measured(
            metrics, what=what, drift=d, change=change, shares=histogram(cur, ref, kind)
        )

    def show(self, found):
        what, d, change = found.what, found.drift, found.change
        chart = B.dist(
            f"Distribution of {small(what)}",
            found.shares,
            "Strength is relative to the threshold: at 1 and above, it counts as drifted.",
        )
        moved = "shifted" if d.drifted else "is stable"
        if d.within_chance:
            moved = "shows no clear shift"
        summary = f"{what} {moved} ({d.said})."
        if change and change.factor >= 2:
            before, now = (fmt_value(v, "pct") for v in (change.before, change.now))
            one = f"The share of rows {self.share} {change.name} went from {before} to {now}."
            summary = f"{summary} {one}" if d.drifted else f"{one} Overall, {small(summary)}"
        return Shown(summary, [chart])


class LabelDrift(_SingleDrift):
    name = "Label drift"
    aka = "train test label drift, target drift"
    question = "Has the thing you predict changed?"
    requires = ("label", "reference_label")
    what, share = "The label", "labelled"

    def _sides(self, ctx):
        both = [ds.df[ds.label] for ds in (ctx.reference, ctx.current)]
        if ctx.task != "classification":
            return both
        return [pd.Series(as_str(y.dropna())) for y in both]


class PredictionDrift(_SingleDrift):
    name = "Prediction drift"
    aka = "train test prediction drift"
    question = "Is the model answering differently from before?"
    advice = (
        "Look for features that drifted. If none did, the model may know its training rows by "
        "heart. Then it is surer about those than about new ones. Where many rows have no "
        "prediction, find out why first."
    )
    requires = ("reference", "predictions")
    labels = {
        **_SingleDrift.labels,
        "prediction_coverage": ("Share of rows with a prediction", "pct"),
        "missing_predictions": ("Rows without a prediction", "int"),
    }
    what, share = "The prediction", "predicted as"

    def default_conditions(self, found):
        shares = "prediction_coverage", "reference_prediction_coverage"
        few = [k for k in shares if found.metrics[k] < NEARLY_ALL]  # which don't speak for all rows
        limits = super().default_conditions(found)
        if found.by_heart:  # it is surer about rows it learned from, and that is no fault
            limits = [c.only_warns(GUESS) for c in limits]
        return limits + [Condition(k, gte(NEARLY_ALL), WARN) for k in few]

    def measure(self, ctx):
        found = super().measure(ctx)
        for start, side in (("", "current"), ("reference_", "reference")):
            there = ctx.predictions.there(side)
            found.metrics[f"{start}prediction_coverage"] = float(there.mean())
            found.metrics[f"{start}missing_predictions"] = int((~there).sum())
        found.data["by_heart"] = found.drift.drifted and knows_by_heart(ctx, same_answers=True)
        found.data["unsaid"] = ctx.reference.trained_on is None
        return found

    def show(self, found):
        out, metrics = super().show(found), found.metrics
        lost, before = metrics["missing_predictions"], metrics["reference_missing_predictions"]
        said = [
            out.summary,
            not_counted(lost, "prediction"),
            not_counted(before, "prediction", where="On the reference, "),
            BY_HEART if found.by_heart else "",
            NOT_SAID if found.by_heart and found.unsaid else "",
        ]
        return Shown(said, out.blocks)

    def _sides(self, ctx):
        both = [(ctx.predictions.raw(k)[0], ctx.predictions.there(k)) for k in SIDES]
        return [pd.Series(said[there]) for said, there in both]

    def _probabilities(self, ctx):
        if len(ctx.classes) != 2 or not all(map(ctx.predictions.mostly_with_proba, SIDES)):
            return None
        what = f"The predicted probability of {ctx.classes[1]}"
        return what, *(pd.Series(ctx.predictions.raw(k)[1][:, 1]) for k in SIDES)


class _Average(NamedTuple):
    column: str
    before: float
    now: float
    moved: Optional[float]  # in spreads. None when a column that was constant moved
    spread_before: float
    spread_now: float


class StatisticsChange(StatisticsCheck, DriftCheck):
    """What ``ColumnProfile`` measures, before and now. Limit how far a number may move with
    ``StatisticsChange().expect("mean.price", vm.near_reference(0.1))``.
    """

    name = "Change in averages"
    weight = 2
    question = "How far did the average and the spread of each number move?"
    labels = {
        **StatisticsCheck.labels,
        "mean_shift": ("Move of the average, in spreads", "num"),
    }

    def measure(self, ctx):
        now, old = ctx.frames.of("current"), ctx.frames.of("reference")
        metrics, averages = {}, []
        for c in (c for c in now if c in old):  # also one that is empty
            here, before = (statistics(side[c], self.quantiles) for side in (now, old))
            metrics.update({f"{k}.{c}": v for k, v in here.items()})
            metrics.update({f"reference_{k}.{c}": v for k, v in before.items()})
            if "mean" in here and "mean" in before:
                move = move_of_average(old[c], now[c])
                if move:
                    move = move / before["std"] if before["std"] else None
                metrics[f"mean_shift.{c}"] = None if move is None else abs(move)
                spreads = before["std"], here["std"]
                averages.append(_Average(str(c), before["mean"], here["mean"], move, *spreads))
        if not averages:
            raise Unavailable("Needs a column of numbers")
        averages.sort(key=lambda a: -math.inf if a.moved is None else -abs(a.moved))
        was_constant = (f"mean_shift.{a.column}" for a in averages if a.moved is None)
        no_value = dict.fromkeys(was_constant, "its spread is zero in the reference")
        return Measured(metrics, averages=averages, no_value=no_value)

    def show(self, found):
        cols = [
            ("Column", "feature"),
            ("Average before", "num"),
            ("Average now", "num"),
            ("Moved by, in spreads", "num"),
            ("Spread before", "num"),
            ("Spread now", "num"),
        ]
        top, rows = found.averages[0], [list(a) for a in found.averages]
        went = f"from {fmt_value(top.before)} to {fmt_value(top.now)}"
        if top.moved == 0:
            summary = "No average moved."
        elif top.moved is None:
            summary = f"The average of {top.column} moved, {went}. Its spread was zero before, so "
            summary += "that can't be counted in spreads."
        else:
            summary = f"The average of {top.column} moved most, {went}."
        moved = [a for a in found.averages if a.moved]
        items = [B.item(a.column, abs(a.moved)) for a in moved[:15]]
        chart = B.bars("How far averages moved, in spreads", items, features=True)
        table = B.table("Averages before and now", cols, rows, limit=100)
        return Shown(summary, [chart, table] if len(items) > 1 else [table])

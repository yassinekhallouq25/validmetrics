"""The model itself: what it relies on, how it was trained, its speed and its settings."""

from __future__ import annotations

import inspect
import time
from typing import Any, Callable, NamedTuple

import numpy as np
import pandas as pd

from ...calc.kinds import CAT, NUM
from ...calc.relations import associations
from ...calc.scores import f1, rmse
from ...calc.settings import described
from ...calc.values import near_one
from ...core import WARN, Condition, Measured, Shown, finite_or_none, lt
from ...data.target import classes_of
from ...display import blocks as B
from ...errors import NotApplicable, Unavailable
from ...wording import fmt_value, not_counted, plural
from .base import ModelCheck


class _Feature(NamedTuple):
    name: Any
    lost: float  # quality, when it is shuffled
    is_used: bool
    twins: list  # features that nearly repeat it, and were shuffled with it


class FeatureImportance(ModelCheck):
    name = "Feature importance"
    aka = "unused features, permutation importance"
    question = "Which features does the model actually rely on?"
    requires = ("model", "label", "predictions")
    labels = {"unused_features": ("Features with no measurable effect", "int")}

    def __init__(self, sample: int = 2000, repeats: int = 5):
        super().__init__()
        self.sample, self.repeats = sample, repeats

    def measure(self, ctx):
        ds, classify = ctx.current, ctx.task == "classification"
        df = ctx.sample(ctx.labelled(), self.sample)
        X = ctx.sample(ctx.inputs(labelled=True), self.sample).reset_index(drop=True)
        # Only ``predict`` is needed, so any wrapper object works, not just scikit-learn models.
        said, there = ctx.predictions.answers(X)
        if not there.any():
            raise Unavailable("The model has no prediction for any row")
        y, said = ctx.target.comparable(df[ds.label])[there], said[there]
        X, unanswered = X[there].reset_index(drop=True), int((~there).sum())

        def score(p, rows):
            return f1(y[rows], p[rows]) if classify else -rmse(y[rows], p[rows])

        base, rng = score(said, slice(None)), np.random.default_rng(ctx.seed)

        def drop(mixed: pd.DataFrame) -> float:
            """How much worse the answers get, in the rows that still have one."""
            now, still = ctx.predictions.answers(mixed)
            if not still.any():
                raise Unavailable("The model has no prediction when a feature is shuffled")
            before = base if still.all() else score(said, still)
            return before - score(now, still)

        features, wanted = [], set(ds.features)
        kinds = {c: ctx.kinds.get(c) or ds.kind(c) for c in ds.inputs}
        for group in self._repeats(df[ds.inputs], kinds):
            if not wanted & set(group):
                continue
            runs = []
            for _ in range(self.repeats):
                mixed, order = X.copy(), rng.permutation(len(X))
                for c in group:
                    mixed[c] = X[c].take(order).reset_index(drop=True)
                runs.append(drop(mixed))
            (near,), _ = near_one(np.array(runs))
            spread = near.std(ddof=1) / np.sqrt(len(runs)) if len(runs) > 1 else 0.0
            # Shuffling an irrelevant feature still moves the score a little, so compare with that.
            lost, used = float(np.mean(runs)), bool(near.mean() > 2 * spread)
            features += [
                _Feature(c, lost, used, [str(k) for k in group if k != c])
                for c in group
                if c in wanted
            ]
        if not features:
            raise Unavailable("Needs a feature")
        features.sort(key=lambda f: -f.lost)
        unused = sum(not f.is_used for f in features)
        metrics = {"unused_features": unused, "top_importance": features[0].lost}
        return Measured(metrics, features=features, classify=classify, unanswered=unanswered)

    @staticmethod
    def _repeats(X: pd.DataFrame, kinds: dict, limit: float = 0.9) -> list:
        """Groups of features that nearly repeat each other.

        Shuffled one at a time, each of two copies looks useless, because the model
        still reads the other one. They are shuffled together instead.
        """
        cols = [c for c in X.columns if kinds[c] in (NUM, CAT)]
        groups = {c: {c} for c in X.columns}
        if 1 < len(cols) <= 80:
            links = np.abs(np.nan_to_num(associations(X[cols], kinds)))
            for i, j in zip(*np.where(np.triu(links, 1) > limit)):
                both = groups[cols[i]] | groups[cols[j]]
                for c in both:
                    groups[c] = both
        distinct = {id(g): g for g in groups.values()}
        return [[c for c in X.columns if c in g] for g in distinct.values()]

    def show(self, found):
        features, unused, notes = found.features, found.metrics["unused_features"], {}
        for i, f in enumerate(features, 1):
            others = ", ".join(f.twins[:3])
            if f.is_used:
                text = f"Number {i} of {len(features)} in importance to the model"
                text += f", together with {others}" if others else ""
            else:
                text = "No measurable effect on the model"
                text += f", even together with {others}" if others else ""
            notes[str(f.name)] = [(text, False)]
        summary = f"The model leans most on {features[0].name}."
        if unused == len(features):
            summary = "No feature had a measurable effect."
        elif unused:
            summary += f" {plural(unused, 'feature')} had no measurable effect."
        note = f"{'F1 lost' if found.classify else 'RMSE added'} when the feature is shuffled."
        if any(f.twins for f in features):
            note += (
                " Features that nearly repeat each other are shuffled together and share one value."
            )
        items = [B.item(str(f.name), max(0.0, f.lost)) for f in features[:20]]
        chart = B.bars("Feature importance", items, "num", features=True, note=note)
        return Shown([summary, not_counted(found.unanswered, "prediction")], [chart], notes)


class _Stage:
    """A boosted model after some of its rounds, for the rows that it was made with."""

    def __init__(self, model: Any, answers: Callable):
        """answers: gives the probabilities when a threshold of yours decides, and else the classes
        or numbers"""
        self.classes_ = classes_of(model)
        self.predict = self.predict_proba = lambda X: answers()


class TrainingCurve(ModelCheck):
    name = "Boosting rounds"
    aka = "boosting overfit, learning curve"
    question = "Did the boosted model keep training after it stopped improving?"
    advice = (
        "Use early stopping on validation data, or lower the number of rounds to about the best "
        "value shown."
    )
    requires = ("model", "label", "reference_label")
    # How to ask each library for an answer after the first k rounds.
    FIRST = {
        "xgboost": lambda k: {"iteration_range": (0, k)},
        "lightgbm": lambda k: {"num_iteration": k},
        "catboost": lambda k: {"ntree_end": k},
    }
    labels = {
        "decline": ("Quality lost by training past the best round", "pct"),
        "best_rounds": ("Best number of rounds", "int"),
        "rounds": ("Rounds that the model uses", "int"),
    }

    def __init__(self, steps: int = 20):
        super().__init__()
        self.steps = steps

    def default_conditions(self, found):
        return [Condition("decline", lt(0.05), WARN)]

    def measure(self, ctx):
        classify, curves = ctx.task == "classification", {}
        for side in ("current", "reference"):
            curves[side], total = self._curve(ctx, side, classify)
        known = [point for point in curves["current"] if point[1] is not None]
        if not known:
            raise Unavailable("Some rows have no prediction after any number of rounds")
        rounds, best = (max if classify else min)(known, key=lambda p: p[1])
        end = curves["current"][-1][1]
        lost, why = abs(best - (end or 0)) / (best or np.inf), ""
        if end is None:  # nothing is as bad as no answer
            lost, why = np.inf, "some rows have no prediction in the end"
        elif end > best == 0:
            lost, why = np.inf, "no percentage tells how much worse than perfect it got"
        return Measured(
            {"decline": lost, "best_rounds": rounds, "rounds": total},
            no_value={"decline": why},
            curves=curves,
            classify=classify,
            ends=(best, end),
        )

    def _curve(self, ctx, which: str, classify: bool) -> tuple:
        """(points of (rounds, score), all rounds) for one side. There is no score when some rows
        have no prediction, or one beyond all bounds."""
        df = ctx.sample(ctx.labelled(which), 10000)
        y = ctx.target.comparable(df[ctx.side(which).label])
        X, points = ctx.sample(ctx.inputs(which, labelled=True), 10000), []
        total, stage = self._stages(ctx.model, X, ctx.threshold is not None)
        # The last one is always there, because that is the model as it is.
        for k in np.unique(np.linspace(1, total, max(2, min(self.steps, total))).astype(int)):
            p, there = ctx.predictions.with_model(stage(int(k))).answers(X)
            score = finite_or_none((f1 if classify else rmse)(y, p)) if there.all() else None
            # Allow two rounding steps per observation. One large target must never
            # hide errors on smaller rows or turn a measurable decline into a perfect fit.
            if score and not classify:
                target = np.asarray(y, dtype=float) + ctx.target.start
                noise = 2 * np.abs(target - np.nextafter(target, 0.0))
                if np.all(np.abs(p - y) <= noise):
                    score = 0.0
            points.append([int(k), score])
        return points, total

    def _stages(self, model: Any, X: pd.DataFrame, rated: bool) -> tuple:
        """(how many rounds the model uses, k -> the same model after only its first k rounds).

        rated: whether to ask for probabilities, because a threshold of yours decides on them
        """
        how = "predict_proba" if rated else "predict"
        if hasattr(model, "steps"):  # a pipeline: prepare the data, then look at the last step
            X = model[:-1].transform(X) if len(model.steps) > 1 else X
            model = model[-1]
        if hasattr(model, "staged_predict"):
            if not hasattr(model, f"staged_{how}"):
                raise Unavailable(f"With a threshold, the model needs staged_{how}")
            said = list(getattr(model, f"staged_{how}")(X))
            return len(said), lambda k: _Stage(model, lambda: said[k - 1])
        library = type(model).__module__.split(".")[0]
        if library not in self.FIRST:
            raise NotApplicable("Only applies to boosted models")
        ask, first = getattr(model, how), self.FIRST[library]
        return self._rounds(model, library), lambda k: _Stage(model, lambda: ask(X, **first(k)))

    @staticmethod
    def _rounds(model: Any, library: str) -> int:
        """How many rounds are behind an answer. After early stopping, these are fewer than there
        are trees."""
        if library == "lightgbm":
            booster = getattr(model, "booster_", model)  # lightgbm.train gives the booster itself
            best = getattr(booster, "best_iteration", 0) or 0
            return best if best > 0 else booster.current_iteration()
        if library == "catboost":
            return model.tree_count_
        best = getattr(model, "best_iteration", None)
        if best is not None:
            return best + 1
        return getattr(model, "get_booster", lambda: model)().num_boosted_rounds()

    def show(self, found):
        lost, (best, end) = found.metrics["decline"], found.ends
        summary = "Quality peaks at {best_rounds} of {rounds} rounds".format(**found.metrics)
        if end is None:  # the numbers of a model that learns too fast can grow without end
            summary += ". In the end, some rows have no prediction."
        elif lost >= 10:  # or infinite, when it was perfect before
            summary += f", at an RMSE of {fmt_value(best)}. In the end, it is {fmt_value(end)}."
        else:
            summary += f" and then drops by {fmt_value(lost, 'pct')}." if lost > 0.001 else "."
        series = [
            {"role": side, "points": [p for p in points if p[1] is not None]}
            for side, points in found.curves.items()
        ]
        title = f"Training curve: {'F1 (macro)' if found.classify else 'RMSE'} by rounds"
        return Shown(summary, [B.line(title, series, "Rounds")])


class PredictionSpeed(ModelCheck):
    name = "Prediction speed"
    aka = "model inference time, latency"
    question = "How long does the model take to answer?"
    advice = (
        "Group requests or export the model. If single answers are slow but batches are "
        "fast, the time goes into overhead."
    )
    requires = ("model",)
    labels = {
        "batch_ms_per_row": ("Milliseconds per row in a batch", "num"),
        "single_ms": ("Milliseconds for one row", "num"),
        "single_ms_p95": ("Milliseconds for one row, slowest 5%", "num"),
    }

    def __init__(self, rows: int = 1000, single_calls: int = 30):
        super().__init__()
        self.rows, self.single_calls = rows, single_calls

    def measure(self, ctx):
        X = ctx.sample(ctx.inputs(), self.rows)
        ctx.model.predict(X.iloc[:1])  # the first call often includes loading

        def clock(part):
            start = time.perf_counter()
            ctx.model.predict(part)
            return (time.perf_counter() - start) * 1000

        batch = float(np.median([clock(X) for _ in range(3)])) / len(X)
        calls = range(min(self.single_calls, len(X)))
        single = np.array([clock(X.iloc[i : i + 1]) for i in calls])
        return Measured(
            {
                "batch_ms_per_row": batch,
                "single_ms": float(np.median(single)),
                "single_ms_p95": float(np.quantile(single, 0.95)),
            },
            batch=len(X),
        )

    def show(self, found):
        one, many = (fmt_value(found.metrics[k]) for k in ("single_ms", "batch_ms_per_row"))
        return Shown(
            f"One answer takes {one} ms, or {many} ms per row in batches of {found.batch:,}."
        )


class _Setting(NamedTuple):
    step: str
    name: str
    value: str
    changed: bool  # from the default


class ModelInfo(ModelCheck):
    name = "Model settings"
    aka = "model info, hyperparameters"
    question = "Which model is this, exactly?"
    requires = ("model",)

    def measure(self, ctx):
        steps = getattr(ctx.model, "steps", None)
        parts = steps if isinstance(steps, list) else [("model", ctx.model)]
        settings = [
            _Setting(str(name), key, described(key, value), self._changed(part, key, value))
            for name, part in parts
            for key, value in self._settings(part)
        ]
        settings.sort(key=lambda s: not s.changed)
        last = type(parts[-1][1])
        what = f"{last.__module__.split('.')[0]} {last.__name__}"
        return Measured(
            {"settings": len(settings)}, model=what, steps=len(parts), settings=settings
        )

    @staticmethod
    def _settings(part) -> list:
        try:
            return sorted(part.get_params(deep=False).items())
        except (AttributeError, TypeError):
            return []

    @staticmethod
    def _changed(part, key, value) -> bool:
        try:
            default = inspect.signature(type(part).__init__).parameters[key].default
        except (KeyError, ValueError, TypeError):
            return False
        return default is not inspect.Parameter.empty and repr(default) != repr(value)

    def show(self, found):
        summary = f"The model is a {found.model}"
        summary += f", at the end of {found.steps} steps." if found.steps > 1 else "."
        if not found.settings:
            return Shown(summary)
        cols = [("Step", "str"), ("Setting", "str"), ("Value", "str")]
        cols.append(("Changed from default", "str"))
        rows = [[*s[:3], "yes" if s.changed else ""] for s in found.settings]
        return Shown(summary, [B.table("Settings", cols, rows, limit=100)])

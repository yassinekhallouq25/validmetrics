"""Does the model beat others: simple ones, and those that you have?"""

from __future__ import annotations

import time
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ...calc.encode import Unit, encode
from ...calc.scores import (
    Chances,
    Scored,
    better_order,
    by_your_function,
    classification_scores,
    codes,
    f1,
    fast_f1,
    regression_scores,
    rmse,
)
from ...calc.values import counted_back, near_one
from ...core import FAIL, WARN, Condition, Coverage, Measured, Shown, finite_or_none, gte
from ...display import blocks as B
from ...errors import Unavailable, lacking
from ...wording import fmt_value, plural
from ..shared.heart import chances_of
from .base import ModelCheck
from .scoring import rows_used

CLOSE = 0.05  # how far behind the best simple model is nearly as good, as a part of its score


def _most_common(y: np.ndarray):
    names, n = np.unique(y, return_counts=True)
    return names[n.argmax()]


class BaselineComparison(ModelCheck):
    name = "Against simple models"
    aka = "simple model comparison, dummy"
    weight = 7
    question = "Does the model beat something trivial?"
    advice = (
        "Check the pipeline for a bug first, such as labels that don't belong to their "
        "rows. If there is none, the features carry little signal, so look for better ones."
    )
    requires = ("reference_label", "label", "predictions")
    labels = {
        "gain": ("Improvement over the best simple model", "pct"),
        "model_score": ("Score of your model", "num"),
        "best_simple_score": ("Score of the best simple model", "num"),
        "certainty": ("Certainty that your model is better", "pct"),
        "constant_certainty": ("Certainty that it beats always giving the same answer", "pct"),
        "constant": ("Always giving the same answer", "num"),
        "roc_auc": ("ROC AUC of your model", "score"),
        "tree_roc_auc": ("ROC AUC of the small tree", "score"),
        "order_certainty": ("Certainty that your probabilities rank rows better", "pct"),
    }

    def default_conditions(self, found):
        limits = [Condition("certainty", gte(0.9), WARN)]
        fails = Condition("certainty", gte(0.1), FAIL)
        if self._ranks_better(found.metrics):
            fails = fails.only_warns("its probabilities rank the rows better than a small tree")
        elif self._nearly_as_good(found.metrics):
            fails = fails.only_warns("it is less than 5% behind a small tree")
        limits.append(fails)
        return limits + self._on_most_rows(found, limits)

    @staticmethod
    def _ranks_better(metrics: dict) -> bool:
        """Whether the probabilities tell more than those of a small tree. Of a rare class, hardly
        any row reaches a probability of 50%. Then the classes look useless, and a good model only
        needs another threshold."""
        return (metrics.get("order_certainty") or 0) >= 0.9

    @staticmethod
    def _nearly_as_good(metrics: dict) -> bool:
        """Whether the model did learn something, and is behind a small tree by next to nothing. Of
        simple data, a tree knows all there is, and a larger model a little less."""
        return metrics["gain"] >= -CLOSE and metrics["constant_certainty"] >= 0.9

    def measure(self, ctx):
        s, classify = ctx.predictions.scored(), ctx.task == "classification"
        learned, tree, chances = self._tiny_tree(ctx, classify)
        if classify:
            y, score, best_of = s.y, f1, max
            fixed, constant = _most_common(learned), "Most frequent class"
        else:
            y, score, best_of = s.y, rmse, min
            fixed, constant = learned.mean(), "Average value"
        guess = np.full(len(y), fixed)
        mine = score(y, s.pred)
        simple = {constant: score(y, guess), "Tree with 3 levels": score(y, tree)}
        best = best_of(simple.values())
        rival = guess if simple[constant] == best else tree
        if best == 0:
            gain = 0.0 if mine == 0 else 1.0 if classify else -1.0
        else:
            gain = (mine - best) / best if classify else (best - mine) / best
        over_guess = self._certainty(y, s.pred, guess, classify, ctx.seed, constant=True)
        over_tree = self._certainty(y, s.pred, tree, classify, ctx.seed)
        metrics = {
            "gain": gain,
            "certainty": over_guess if rival is guess else over_tree,
            "constant_certainty": over_guess,
            "model_score": mine,
            "best_simple_score": best,
            **self._order(ctx, s, chances),
            **self._constant_scores(ctx, s, guess, learned),
            **rows_used(ctx),
        }
        return Measured(metrics, simple=simple, classify=classify, two=len(ctx.classes) == 2)

    @staticmethod
    def _order(ctx, s: Scored, chances: Optional[np.ndarray]) -> dict:
        """How well the probabilities put the rows in order, next to those of the small tree."""
        if s.proba is None or chances is None:
            return {}
        sure = np.isfinite(s.proba).all(axis=1)
        names = "roc_auc", "tree_roc_auc", "order_certainty"
        found = better_order(s.y[sure], s.proba[sure], chances[sure], ctx.classes)
        return {} if None in found else dict(zip(names, found))

    @staticmethod
    def _tiny_tree(ctx, classify: bool) -> tuple:
        """(the reference labels it learned from, its answers for the current rows, and for classes
        their probabilities)."""
        cols = ctx.frames.columns()
        if not cols:
            raise Unavailable("Needs at least one feature")
        ds = ctx.reference
        # The same length and seed on both, so the same rows.
        labels, here = ctx.sample(ctx.labelled("reference"), 20000), ctx.has_label("reference")
        known = ctx.sample(ctx.frames.of("reference")[cols][here], 20000)
        fresh = ctx.frames.of()[cols][ctx.predictions.kept()]
        X = encode(pd.concat([known, fresh], ignore_index=True), ctx.frames.kinds)
        learned = ctx.target.comparable(labels[ds.label])
        make, unit = DecisionTreeClassifier, Unit()
        if not classify:
            make, unit = DecisionTreeRegressor, Unit.of(learned)
        tree = make(max_depth=3, random_state=ctx.seed)
        tree.fit(X.iloc[: len(labels)], unit.put(learned))
        fresh = X.iloc[len(labels) :]
        chances = chances_of(tree, fresh, ctx.classes) if classify else None
        return learned, unit.back(tree.predict(fresh)), chances

    @staticmethod
    def _certainty(y, mine, rival, classify, seed: int, constant=False, rounds: int = 200):
        """How often the model wins on resampled rows.

        Both are scored on the same rows, so that luck they share cancels out. To equal a small tree
        is half a win: on easy data, no model can do better. To equal a constant answer is none,
        unless that one makes no mistake.
        """
        rng, size = np.random.default_rng(seed), min(len(y), 20000)
        if classify:
            truth, a, b, k = codes(y, mine, rival)

            def lost(answers, i):
                return 1 - fast_f1(truth[i], answers[i], k)
        else:
            (a, b), _ = near_one(mine - y, rival - y)
            a, b = a**2, b**2

            def lost(errors, i):
                return errors[i].mean()

        wins = 0.0
        for _ in range(rounds):
            i = rng.integers(0, len(y), size)
            ours, theirs = lost(a, i), lost(b, i)
            wins += 1 if ours < theirs else 0.5 * (ours == theirs and (theirs == 0 or not constant))
        return wins / rounds

    @staticmethod
    def _constant_scores(ctx, s: Scored, guess, learned) -> dict:
        """What always giving the same answer would score."""
        if ctx.task == "classification":  # with the class shares as probabilities
            share = np.array([(learned == c).mean() for c in ctx.classes])
            chances = Chances(s.y, np.tile(share, (len(guess), 1)))
            fixed = Scored(s.y, guess, None)
            scores = classification_scores(fixed, ctx.classes, chances, ctx.seed)
            scores = {k: v for k, v in scores.items() if "." not in k}  # not those of each class
        else:
            scores = regression_scores(Scored(s.y, guess, None, s.start))
        same = ("mape_coverage", "mape_excluded_rows")  # as those of any other model
        return {f"constant.{k}": v for k, v in scores.items() if k not in same}

    def show(self, found):
        metrics = found.metrics
        word, way, fmt = "RMSE", "lower is better", "num"
        if found.classify:
            word, way, fmt = "F1 (macro)", "higher is better", "score"
        verb = "does not beat"
        if metrics["certainty"] >= 0.9:
            verb = "beats"
        elif metrics["gain"] > 0 or metrics["certainty"] >= 0.1:
            verb = "is not clearly better than"
        elif self._nearly_as_good(metrics):
            verb = "is slightly behind"
        mine, best = metrics["model_score"], metrics["best_simple_score"]
        against, order = f"{word} {fmt_value(mine, fmt)} against {fmt_value(best, fmt)}", ""
        if metrics["certainty"] < 0.9 and self._ranks_better(metrics):
            ours, theirs = (fmt_value(metrics[k], "score") for k in ("roc_auc", "tree_roc_auc"))
            order = f"Its probabilities do put the rows in a better order (ROC AUC {ours} against "
            # When its classes do win, but on too few rows to be sure, the threshold is fine.
            other = found.two and metrics["gain"] < 0.01
            order += f"{theirs})" + (", so look for a better threshold." if other else ".")
        items = [B.item("Your model", mine)]
        items += [B.item(k, v, muted=True) for k, v in found.simple.items()]
        return Shown(
            [
                f"Your model {verb} the best simple one ({against}).",
                order,
                *self._about_gaps(found),
            ],
            [B.bars("Your model against simple ones", items, fmt, note=f"{word}, {way}.")],
        )


class ModelComparison(ModelCheck):
    """Compare several models on the same data.

    ``models`` maps a name to an object with ``predict``.
    """

    name = "Model comparison"
    aka = "multi model performance report"
    question = "Which model is best, and is the difference real?"
    requires = ("label",)
    labels = {
        "best_score": ("Best score", "num"),
        "lead": ("Lead over the runner-up", "num"),
        "lead_is_real": ("Confidence that the lead is real", "pct"),
        "labelled_rows": ("Rows with a label", "int"),
    }
    SAMPLE = 20000  # rows to score at most. Each model has to answer for all of them

    def __init__(self, models: dict, scorer: Optional[Callable] = None, rounds: int = 300):
        """scorer: function of (true, predicted), higher is better.

        The default is macro F1 for classes and minus RMSE for numbers.
        """
        super().__init__()
        if len(models) < 2:
            raise ValueError("Pass at least two models")
        known: dict = {}
        for name in models:  # a report calls a model by its name as a text
            other = known.setdefault(str(name), name)
            if other is not name:
                raise ValueError(
                    f"The names {other!r} and {name!r} read the same in a report. Give one of the "
                    "two models another name"
                )
        self.models, self.scorer, self.rounds = models, scorer, rounds

    def measure(self, ctx):
        if ctx.model is None:  # a model tells the task and the classes, so take the first
            ctx = ctx.with_model(next(iter(self.models.values())))
        classify, X = ctx.task == "classification", ctx.inputs(labelled=True)
        # The same length and seed on both, so the same rows.
        y = ctx.target.comparable(ctx.sample(ctx.labelled(), self.SAMPLE)[ctx.label])
        picked = ctx.sample(pd.Series(np.arange(len(X))), self.SAMPLE).to_numpy()
        answers, broken, speed = {}, {}, {}
        for name, m in self.models.items():
            start = time.perf_counter()
            try:
                said, there = ctx.with_model(m).predictions.answers(X)
            except Exception as e:
                why = f"The model {name!r} can't be compared. {e}"
                raise lacking(getattr(e, "lacks", ""), why) from e
            speed[name] = (time.perf_counter() - start) / len(X) * 1e6
            if there.all():
                answers[name] = said[picked]
            else:  # nobody knows how good it would be there, and these are often the hard rows
                gaps = plural(int((~there).sum()), "row")
                broken[name] = f"no {'prediction' if classify else 'finite number'} for {gaps}"

        score, score_rows = self._scorers(y, answers, classify, ctx.target.start)
        scores = {
            k: by_your_function(score, (y, p), f"The score of the model {k!r}")
            for k, p in answers.items()
        }
        # No model is better or worse than one whose score is no number.
        odd = {k: v for k, v in scores.items() if finite_or_none(v) is None}
        broken.update({k: f"its score is {v}" for k, v in odd.items()})
        ranked = sorted((k for k in scores if k not in odd), key=lambda k: -scores[k])
        coverage = Coverage("model", len(ranked), broken)
        draws = self._resample(ranked, len(y), score_rows, ctx.seed)
        # RMSE is scored as minus RMSE, so that higher is always better.
        flip = -1 if self.scorer is None and not classify else 1
        rows = {k: [scores[k] * flip, *self._range(draws[k] * flip), speed[k]] for k in ranked}
        rows.update({k: [np.nan, np.nan, np.nan, speed[k]] for k in broken})
        table = pd.DataFrame(
            list(rows.values()),
            index=pd.Index(list(rows), tupleize_cols=False),
            columns=["score", "low", "high", "microseconds_per_row"],
        )
        metrics = {
            "best_score": scores[ranked[0]] * flip,
            **self._lead(ranked, scores, draws),
            **{f"score.{k}": rows[k][0] for k in speed},
            "labelled_rows": len(X),
            "evaluated_rows": len(y),
        }
        no_value = {f"score.{k}": "the model has none" for k in broken}
        no_value["lead_is_real"] = "most random samples of the rows have no score"
        if len(ranked) < 2:
            no_value.update(dict.fromkeys(("lead", "lead_is_real"), "only one model has a score"))
        return Measured(
            metrics,
            coverage=coverage,
            no_value=no_value,
            models=table,
            ranked=len(ranked),
            classify=classify,
        )

    @staticmethod
    def _lead(ranked: list, scores: dict, draws: dict) -> dict:
        """How far the best model is ahead, and how often it still is on random rows."""
        if len(ranked) < 2:
            return {"lead": None, "lead_is_real": None}
        a, b = ranked[:2]
        known = np.isfinite(draws[a]) & np.isfinite(draws[b])
        sure = float((draws[a] > draws[b])[known].mean()) if known.mean() >= 0.5 else None
        return {"lead": scores[a] - scores[b], "lead_is_real": sure}

    @staticmethod
    def _range(draws: np.ndarray) -> list:
        """Where the true score probably lies."""
        known = draws[np.isfinite(draws)]
        return list(np.quantile(known, [0.025, 0.975])) if len(known) else [np.nan, np.nan]

    def _scorers(self, y, answers: dict, classify: bool, start: int) -> tuple:
        """(score of all rows, score of one model on some rows).

        start: see ``Target.start``. Your own function gets the numbers as they are
        """
        if classify and self.scorer is None:
            # Repeated hundreds of times, so F1 is computed on integer codes.
            known, *coded, k = codes(y, *answers.values())
            coded = dict(zip(answers, coded))
            return f1, lambda name, i: fast_f1(known[i], coded[name][i], k)
        score = self.scorer or (lambda t, p: -rmse(t, p))
        if self.scorer and start:

            def score(t, p):
                return self.scorer(counted_back(t, start), counted_back(p, start))

        return score, lambda name, i: score(y[i], answers[name][i])

    def _resample(self, names: list, size: int, score_rows: Callable, seed: int) -> dict:
        """Scores on random rows. The same rows for every model, so shared luck cancels out."""
        rng = np.random.default_rng(seed)
        draws: dict = {k: [] for k in names}
        for _ in range(self.rounds):
            i = rng.integers(0, size, size)
            for k in names:
                try:
                    draws[k].append(float(score_rows(k, i)))
                except Exception:  # such as ROC AUC for rows that are all of one class
                    draws[k].append(np.nan)
        return {k: np.array(v) for k, v in draws.items()}

    def show(self, found):
        table, sure = found.models.head(found.ranked), found.metrics["lead_is_real"]
        if self.scorer is not None:
            word, fmt, way = "Score", "num", "higher is better"
        elif found.classify:
            word, fmt, way = "F1 (macro)", "score", "higher is better"
        else:
            word, fmt, way = "RMSE", "num", "lower is better"
        a, b = [*table.index, None][:2]
        summary = f"{a} is ahead of {b}, but the lead could be chance."
        if found.ranked < 2:
            summary = f"Only {a} has a score, so there is nothing to compare it with."
        elif not found.metrics["lead"]:
            summary = f"{a} and {b} do equally well."
        elif sure is not None and sure >= 0.95:
            summary = f"{a} beats {b} with {fmt_value(sure, 'pct')} confidence."
        rows, every = (found.metrics[k] for k in ("evaluated_rows", "labelled_rows"))
        if rows < every:
            some = f"Scored on {rows:,} random rows of the {every:,} with a label."
            summary = f"{summary} {some}"
        items = [
            B.item(str(k), score, low=low, high=high, muted=i > 0)
            for i, (k, score, low, high, _) in enumerate(table.itertuples())
        ]
        note = f"{word}, {way}. Thin lines show the range that the true score probably lies in."
        cols = [("Model", "str"), ("Microseconds per row", "num")]
        speed = [[str(k), v] for k, v in found.models["microseconds_per_row"].items()]
        return Shown(
            summary,
            [
                B.bars("Models compared", items, fmt, note=note),
                B.table("Prediction time", cols, speed),
            ],
        )

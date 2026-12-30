"""How good are predicted classes, overall and for each class?"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import metrics as M

from ...calc.scores import classification_scores, f1_noise, for_scorers, others
from ...core import FAIL, WARN, Condition, Measured, Shown, gte, no_worse_than_reference
from ...data.predictions import NEARLY_ALL
from ...display import blocks as B
from ...display.examples import Rows, marked, spread_out
from ...wording import capital, fmt_value, not_counted, plural, rows_of
from ..shared.heart import knows_by_heart
from .base import PROBA, REBUILT, SCORERS, ModelCheck
from .probabilities import NEEDS, by_true_class, separation_of
from .scoring import (
    QualityCheck,
    about_rebuilt,
    if_there,
    never_learned,
    of_few_rows,
    rows_rated,
    rows_used,
    true_and_predicted,
)


def _both(ctx) -> dict:
    """The rows with a label and a prediction, of each side that has some."""
    found = {"current": ctx.predictions.scored(), "reference": if_there(ctx.predictions.scored)}
    return {side: s for side, s in found.items() if s is not None}


class ClassificationQuality(QualityCheck):
    name = "Prediction quality"
    aka = "train test single dataset performance, ROC report, PR curve, accuracy, metrics"
    requires = NEEDS
    headline = ("f1", "accuracy", "precision", "recall", "roc_auc")
    by_proba = ("roc_auc", "average_precision", "log_loss")
    yours_rest_on = "scorer_coverage"
    goal = ("f1", gte)
    finds_rows = True
    labels = {
        "f1": ("F1 (macro)", "score"),
        "accuracy": ("Accuracy", "pct"),
        "precision": ("Precision (macro)", "pct"),
        "recall": ("Recall (macro)", "pct"),
        "roc_auc": ("ROC AUC", "score"),
        "balanced_accuracy": ("Balanced accuracy", "pct"),
        "mcc": ("Matthews correlation", "score"),
        "average_precision": ("Average precision", "score"),
        "log_loss": ("Log loss", "num"),
        "tpr": ("True positive rate", "pct"),
        "fpr": ("False positive rate", "pct"),
        "tnr": ("True negative rate", "pct"),
        "fnr": ("False negative rate", "pct"),
    }

    def label_of(self, metric):
        base, dot, name = metric.partition(".")
        if dot and base in ("f1", "precision", "recall"):  # one class, so not a macro average
            label, fmt = self.labels[base]
            return f"{label.replace(' (macro)', '')} of {name}", fmt
        return super().label_of(metric)

    def default_conditions(self, found):
        limits = [
            Condition("f1", no_worse_than_reference(0.05), WARN),
            Condition("f1", no_worse_than_reference(0.15, errors=3.5), FAIL),
        ]
        # Classes can stay the same while the order of the probabilities gets lost.
        if self._compares_ranking(found.metrics):
            limits += [
                Condition("roc_auc", no_worse_than_reference(0.05), WARN),
                Condition("roc_auc", no_worse_than_reference(0.15, errors=3.5), FAIL),
            ]
        limits = self._no_fail_by_heart(found, limits)
        return limits + self._on_most_rows(found, limits)

    def _compares_ranking(self, metrics) -> bool:
        """Not when the reference hardly has any probabilities."""
        both = None not in (metrics.get(k) for k in ("roc_auc", "reference_roc_auc"))
        usual = (metrics.get("reference_proba_coverage") or 0) >= NEARLY_ALL
        return both and usual

    def _rows(self, ctx, which):
        out, proba = super()._rows(ctx, which), ctx.predictions.raw(which)[1]
        rated = {} if proba is None else rows_rated(ctx, which)
        out.update({k: rated.get(k) for k in (*PROBA, REBUILT)})
        if self.scorers:
            s, labelled = if_there(ctx.predictions.scored, which), int(ctx.has_label(which).sum())
            got = 0 if s is None else len(for_scorers(s).y)
            out.update(zip(SCORERS, (got / labelled, labelled - got)))
        return out

    def measure(self, ctx):
        both, classes = _both(ctx), ctx.classes
        chances = {side: if_there(ctx.predictions.chances, side) for side in both}
        scores = {
            side: classification_scores(s, classes, chances[side], ctx.seed, self.scorers)
            for side, s in both.items()
        }
        s, old = both["current"], scores.get("reference")
        if old:  # in a small batch, a rare class that is never found hides how much F1 can vary
            now, before = both["current"], both["reference"]
            noise = f1_noise(before.y, before.pred, ctx.seed, len(now.y))
            same = f1_noise(now.y, now.pred, ctx.seed, len(before.y))
            scores["current"]["noise.f1"] = max(noise, scores["current"]["noise.f1"])
            old["noise.f1"] = of_few_rows(old["noise.f1"], len(before.y), same)
            if None not in (scores["current"].get("noise.roc_auc"), old.get("noise.roc_auc")):
                now, before = chances["current"], chances["reference"]
                same = scores["current"]["noise.roc_auc"] * (len(now.y) / len(before.y)) ** 0.5
                old["noise.roc_auc"] = of_few_rows(old["noise.roc_auc"], len(before.y), same)
        curves, separation = {}, {}
        if chances["current"] is not None:
            # Of two classes, the positive one tells all.
            drawn = [1] if len(classes) == 2 else range(len(classes[:12]))
            curves = {classes[k]: self._curves(k, classes[k], chances) for k in drawn}
            if len(classes) != 2:
                y, proba = chances["current"].y.astype(str), chances["current"].proba
                separation = {c: separation_of(proba[:, k], y == c) for k, c in enumerate(curves)}
        new = others(ctx.target.learned, s.y) if ctx.target.learned else []
        rows = {c: int((s.y.astype(str) == c).sum()) for c in [*classes, *others(classes, s.y)]}
        why = "the rows with a probability are all of one class"
        if chances["current"] is None:
            given = ctx.predictions.raw()[1] is not None
            why = "no row has a probability" if given else "there are no probabilities"
        no_value = dict.fromkeys((*self.by_proba, *PROBA, REBUILT), why)
        no_value.update(self._no_value(scores["current"]))
        for c in (c for c, n in rows.items() if not n):
            no_value.update({f"{k}.{c}": f"no row is {c}" for k in ("f1", "precision", "recall")})
        return Measured(
            self._of_both(ctx, scores["current"], old),
            self._mistakes(ctx, s),
            no_value=no_value,
            basis=rows_of(rows),
            rows_of=rows,
            classes=[*classes, *others(classes, s.y, s.pred)],
            names_of=classes,
            compared=old is not None,
            by_heart=old is not None and knows_by_heart(ctx),
            unsaid=old is not None and ctx.reference.trained_on is None,
            gaps={side: self._gaps(ctx, side) for side in both},
            new={c: int((s.y == c).sum()) for c in new},
            curves=curves,
            separation={c: shares for c, shares in separation.items() if shares},
        )

    @staticmethod
    def _gaps(ctx, which: str) -> tuple:
        """Of the labelled rows of one side, (how many have a prediction and no probability, whether
        some have a probability and no prediction)."""
        known, said = ctx.has_label(which), ctx.predictions.there(which)
        if ctx.predictions.raw(which)[1] is None:
            return 0, False
        sure = ctx.predictions.with_proba(which)
        return int((known & said & ~sure).sum()), bool((known & sure & ~said).any())

    @staticmethod
    def _curves(k: int, name: str, both: dict) -> dict:
        """The ROC and precision-recall curves of one class, for both sides."""
        out, grid = {"roc": {}, "pr": {}}, np.linspace(0, 1, 101)
        for side, chances in both.items():
            if chances is None:
                continue
            yes, p = chances.y.astype(str) == name, chances.proba[:, k]
            if not 0 < yes.sum() < len(yes):
                continue
            fpr, tpr, _ = M.roc_curve(yes, p)
            tpr = np.interp(grid, fpr, tpr)
            tpr[0] = 0
            precision, recall, _ = M.precision_recall_curve(yes, p)
            # Precision between two points is not a straight line, so take the step at each recall.
            at = [precision[np.flatnonzero(recall >= g)[-1]] for g in grid[1:]]
            out["roc"][side] = np.column_stack([grid, tpr])
            out["pr"][side] = np.column_stack([grid[1:], at])
        return out

    @staticmethod
    def _mistakes(ctx, s) -> Rows:
        """The rows with a wrong prediction. With probabilities, the surest come first."""
        size, places = len(ctx.current), np.flatnonzero(ctx.predictions.kept())
        rows = Rows(
            marked(places[s.y.astype(str) != s.pred.astype(str)], size),
            beside=true_and_predicted(ctx),
            hidden=[ctx.label],
        )
        if s.proba is not None:
            sure = s.proba.max(axis=1)
            every = spread_out(sure, places, size)
            rows.beside["Probability"] = lambda at: [fmt_value(p, "pct") for p in every[at]]
            rows.order = places[np.argsort(-sure, kind="stable")]
        return rows

    def show(self, found):
        metrics = found.metrics
        summary = f"F1 is {fmt_value(metrics['f1'], 'score')}"
        if found.compared:
            old = fmt_value(metrics["reference_f1"], "score")
            summary += f", against {old} on the reference"
        said = [f"{summary}.", *self._about_gaps(found), never_learned(found.new)]
        return Shown(
            [*said, *self._about_reference(found), *self._about_yours(found)],
            [
                *(self._tiles(found), self._by_class(found), self._sizes(found)),
                *self._all_curves(found),
            ],
            rows="Wrong predictions" + (", the surest first" if found.curves else ""),
        )

    def _about_gaps(self, found, side=""):
        metrics, where = found.metrics, "On the reference, " if side else ""
        unsure, rated = found.gaps["reference" if side else "current"]
        lost, yours = metrics[f"{side}missing_predictions"], " or your own metrics"
        fewer = metrics.get(f"{side}missing_for_scorers", 0)  # when you have some
        f1 = f" for F1{yours if fewer else ''}" if rated else ""
        said = [not_counted(lost, "prediction", f1, where)]
        if metrics[f"{side}proba_coverage"] == 0:
            return [*said, capital(f"{where}no row has a probability, so there is no ROC AUC.")]
        roc_auc = f" for ROC AUC{yours if fewer > lost else ''}"
        scores = "ROC AUC, average precision, log loss" + (
            " and your metrics" if self.scorers else ""
        )
        return [
            *said,
            not_counted(unsure, "probability", roc_auc, where),
            about_rebuilt(metrics, found.names_of, scores, side),
        ]

    @staticmethod
    def _by_class(found) -> dict:
        metrics = found.metrics
        shown = [c for c in found.classes if metrics.get(f"f1.{c}") is not None]
        if len(shown) > 2:  # the weakest of many come first
            shown = sorted(shown, key=lambda c: metrics[f"f1.{c}"])[:20]
        charts = []
        for name, title in (("f1", "F1"), ("precision", "Precision"), ("recall", "Recall")):
            keys = {c: f"{name}.{c}" for c in shown}
            items = [
                B.item(c, metrics[k], ref=metrics.get(f"reference_{k}")) for c, k in keys.items()
            ]
            charts.append(B.bars(title, items, "score"))
        return B.beside("Scores by class", charts, legend=found.compared)

    @staticmethod
    def _sizes(found) -> dict:
        """How many rows the scores of each class rest on, the fewest first."""
        rows = sorted(found.rows_of.items(), key=lambda r: r[1])[:20]
        return B.bars("Rows by class", [B.item(c, n) for c, n in rows], "int")

    def _all_curves(self, found) -> list:
        """For two classes the curves of the positive one, otherwise a tab for each class."""
        views = []
        for name, curves in found.curves.items():
            blocks = self._drawn(curves)
            if name in found.separation:
                blocks.append(by_true_class(found.separation[name], name, "Other classes"))
            if blocks:
                views.append({"name": name, "blocks": blocks})
        if len(found.curves) == 1:
            return [b for v in views for b in v["blocks"]]
        return [B.tabs("One class against the rest", views)] if views else []

    @staticmethod
    def _drawn(curves: dict) -> list:
        roc, pr = (
            [{"role": side, "points": points} for side, points in curves[k].items()]
            for k in ("roc", "pr")
        )
        if not roc:
            return []
        axes, pct = ("False positive rate", "True positive rate"), dict(x_fmt="pct", y_fmt="pct")
        both = [
            B.line("ROC curve", roc, *axes, diagonal=True, **pct),
            B.line("Precision-recall curve", pr, "Recall", "Precision", y_range=[0, 1], **pct),
        ]
        return [B.beside("", both)]


class ConfusionMatrix(ModelCheck):
    name = "Confusion matrix"
    aka = "confusion matrix report"
    question = "Which classes get mistaken for which?"
    requires = NEEDS
    labels = {"worst_recall": ("Lowest recall of any class", "pct")}

    def default_conditions(self, found):
        return self._on_most_rows(found)

    def measure(self, ctx):
        both = _both(ctx)
        every = [v for s in both.values() for v in (s.y, s.pred)]
        names = [*ctx.classes, *others(ctx.classes, *every)]
        tables = {
            side: pd.DataFrame(M.confusion_matrix(s.y, s.pred, labels=names), names, names)
            for side, s in both.items()
        }
        table = tables["current"].to_numpy()
        total = table.sum(axis=1)
        recall = np.diag(self._shares(table))[total > 0]
        metrics = {"worst_recall": float(recall.min()), **rows_used(ctx)}
        return Measured(metrics, tables=tables)

    @staticmethod
    def _shares(table: np.ndarray) -> np.ndarray:
        """Each row of the table as shares of its true class."""
        total = table.sum(axis=1, keepdims=True)
        return np.divide(table, total, out=np.zeros(table.shape), where=total > 0)

    def show(self, found):
        table = found.tables["current"].to_numpy()
        names = list(found.tables["current"].index)
        mistakes = np.where(np.eye(len(names), dtype=bool), -1, table)
        i, j = np.unravel_index(mistakes.argmax(), mistakes.shape)
        summary = "No mistakes."
        if mistakes.max() > 0:
            many = plural(int(table[i, j]), "row")
            summary = f"The most common mistake is {names[i]} predicted as {names[j]} ({many})."
        keep = np.sort(np.argsort(-table.sum(axis=1))[:15])  # the most common classes
        shown, part = [names[k] for k in keep], np.ix_(keep, keep)
        omitted = np.setdiff1d(np.arange(len(names)), keep)
        columns = shown.copy()
        if omitted.size:
            other = "Other predictions"
            while other in names:
                other += "*"
            columns.append(other)
        charts = []
        for side, counts in found.tables.items():
            counts, axes = counts.to_numpy(), ("True class", "Predicted class")
            visible = counts[part]
            if omitted.size:
                rest = counts[np.ix_(keep, omitted)].sum(axis=1)
                visible = np.column_stack((visible, rest))
            charts.append(
                B.matrix(
                    found.names.of(side),
                    shown,
                    columns,
                    self._shares(visible),
                    "seq",
                    "pct",
                    *axes,
                    labels=visible,
                )
            )
        note = "Each row with observations adds up to 100%."
        if omitted.size:
            note += (
                " Showing the 15 most frequent current classes. "
                "The last column groups all other predictions."
            )
        return Shown(
            [summary, *self._about_gaps(found)], [B.beside("Confusion matrix", charts, note=note)]
        )

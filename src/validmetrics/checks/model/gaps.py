"""Which rows do the scores rest on? Those without a label, a prediction or a probability don't
count for all of them."""

from __future__ import annotations

import numpy as np

from ...core import FAIL, WARN, Condition, Measured, Shown, eq, lte
from ...display import blocks as B
from ...display.examples import Rows
from ...wording import fmt_value, says
from .base import ModelCheck


class MissingPredictions(ModelCheck):
    name = "Missing predictions"
    aka = "coverage, null predictions, missing probabilities, rows without an answer"
    weight = 8
    certain = True
    question = "Does every row have a prediction?"
    advice = (
        "Find out why these rows got no answer, such as a gap in a feature or a call that failed. "
        "Until then, the scores say nothing about them, and they are often the hard ones. Correct "
        "labels that can't be used at their source."
    )
    requires = ("predictions",)
    finds_rows = True
    labels = {
        "missing_share": ("Share of rows without a prediction", "pct"),
        "missing_rows": ("Rows without a prediction", "int"),
        "no_proba_share": ("Share of rows with a prediction but no probability", "pct"),
        "no_proba_rows": ("Rows with a prediction but no probability", "int"),
        "invalid_label_rows": ("Rows with a label that is no finite number", "int"),
        "unlabelled_rows": ("Rows without a label", "int"),
        "unlabelled_share": ("Share of rows without a label", "pct"),
        "scored_rows": ("Rows with a label and a prediction", "int"),
        "chances_rows": ("Rows with a label and a probability", "int"),
    }

    def default_conditions(self, found):
        limits = [
            Condition("missing_share", eq(0), WARN),
            Condition("missing_share", lte(0.05), FAIL),
        ]
        if "no_proba_share" in found.metrics:
            limits.append(Condition("no_proba_share", eq(0), WARN))
        if "invalid_label_rows" in found.metrics:
            limits.append(Condition("invalid_label_rows", eq(0), WARN))
        return limits

    def measure(self, ctx):
        said, sure = ctx.predictions.there(), ctx.predictions.with_proba()
        metrics = {"missing_share": float((~said).mean()), "missing_rows": int((~said).sum())}
        lacks = np.where(said, "", "prediction").astype(object)  # what each row lacks
        if ctx.predictions.raw()[1] is not None:
            unsure = said & ~sure
            metrics["no_proba_share"] = float(unsure.mean())
            metrics["no_proba_rows"] = int(unsure.sum())
            lacks[unsure] = "probability"
        if ctx.label is not None:
            known, gone = ctx.has_label(), ctx.no_label()
            metrics["unlabelled_rows"] = int(gone.sum())
            metrics["unlabelled_share"] = float(gone.mean())
            if ctx.task == "regression":
                odd = ~known & ~gone
                metrics["invalid_label_rows"] = int(odd.sum())
                lacks[odd & (lacks == "")] = "usable label"
            metrics["scored_rows"] = int((known & said).sum())
            if "no_proba_share" in metrics:
                metrics["chances_rows"] = int((known & sure).sum())
        both = len({*lacks} - {""}) > 1
        rows = Rows(lacks != "", beside={"Missing": lacks} if both else {})
        return Measured(metrics, rows, size=len(said))

    def show(self, found):
        metrics, blocks = found.metrics, []
        missing, unsure = metrics["missing_rows"], metrics.get("no_proba_rows", 0)
        invalid = metrics.get("invalid_label_rows", 0)
        summary = "Every row has a prediction."
        if missing:
            share = fmt_value(metrics["missing_share"], "pct")
            summary = f"{says(missing, 'row', 'have')} no prediction, {share} of all."
        if unsure:
            summary += f" {says(unsure, 'row', 'have')} a prediction but no probability."
        if invalid:
            summary += f" {says(invalid, 'row', 'have')} a label that is no finite number."
        if metrics.get("unlabelled_rows"):
            share = fmt_value(metrics["unlabelled_share"], "pct")
            many = says(metrics["unlabelled_rows"], "row", "have")
            summary += f" {many} no label yet, {share} of all."
        counts = {
            "All rows": found.size,
            "With a label and a prediction": metrics.get("scored_rows"),
            "With a label and a probability": metrics.get("chances_rows"),
        }
        items = [B.item(k, n) for k, n in counts.items() if n is not None]
        if min(i["value"] for i in items) < found.size:
            blocks.append(B.bars("Rows behind the scores", items, "int"))
        lacks = ("a prediction", missing), ("a probability", unsure), ("a usable label", invalid)
        what = " or ".join(word for word, n in lacks if n)
        return Shown(summary, blocks, rows=f"Rows without {what}")

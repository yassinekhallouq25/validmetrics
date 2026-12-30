"""Which rows do the scores rest on? Those without a label, a prediction or a probability don't
count for all of them."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...calc.placeholders import can_be_a_gap, is_a_gap
from ...core import FAIL, WARN, Condition, Measured, Shown, eq, lte
from ...display import blocks as B
from ...display.examples import Rows
from ...snippets import source
from ...wording import fmt_value, plural, says, some
from .base import NO_ANSWER, ModelCheck

SLACK = 0.1  # that a probability and its class can be apart, such as after rounding


def _in_disguise(ctx) -> list:
    """The predicted classes that look like a gap, the most common one first. Turning a column into
    texts makes a class called 'nan' of its gaps. One that the label or the model knows is real."""
    said, known = pd.Series(ctx.predictions.raw()[0], dtype=object), ctx.target.expected
    names = pd.Series(said.value_counts().index, dtype=object)
    looks = can_be_a_gap(names) if known else is_a_gap(names)
    real = names.str.casefold().isin([name.casefold() for name in known])
    return [*names[looks & ~real]]


def _against_probability(ctx) -> np.ndarray:
    """True for each row whose class can't come from its probabilities, by more than rounding.

    Of two classes, the threshold that explains most rows is taken as yours. With more, the class
    with the highest probability is expected.
    """
    said, proba = ctx.predictions.raw()
    names = [str(c) for c in ctx.classes]
    code = pd.Index(names).get_indexer(pd.Series(said, dtype=object).astype(str))
    known = ctx.predictions.there() & ctx.predictions.with_proba() & (code >= 0)
    odd = np.zeros(len(code), dtype=bool)
    if known.sum() < 30:
        return odd
    p, code = proba[known], code[known]
    if len(names) == 2:
        level, at = np.unique(p[:, 1], return_inverse=True)
        yes = np.bincount(at, code == 1, minlength=len(level))
        no = np.bincount(at, code == 0, minlength=len(level))
        # With the threshold at a level, the rows right on it can be of either class.
        wrong = np.cumsum(yes) - yes + no.sum() - np.cumsum(no)
        threshold = level[int(wrong.argmin())]
        gap = np.where(code == 1, threshold - p[:, 1], p[:, 1] - threshold)
    else:
        gap = p.max(axis=1) - p[np.arange(len(p)), code]
    odd[known] = gap > SLACK
    return odd


class MissingPredictions(ModelCheck):
    name = "Missing predictions"
    aka = "coverage, null predictions, missing probabilities, rows without an answer"
    weight = 8
    certain = True
    question = "Does every row have a prediction?"
    advice = (
        f"{NO_ANSWER} Correct labels that can't be used at their source. Where a class and its "
        "probability say different things, one of them is from another row or another model."
    )
    requires = ("predictions",)
    finds_rows = True
    labels = {
        "missing_share": ("Share of rows without a prediction", "pct"),
        "missing_rows": ("Rows without a prediction", "int"),
        "disguised_rows": ("Rows with a prediction that looks like a gap", "int"),
        "contradicting_rows": ("Rows with a class that their probability speaks against", "int"),
        "undecided_rows": ("Rows with the same probability for every class", "int"),
        "tied_rows": ("Rows where two or more classes are the most likely one", "int"),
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
        if found.metrics.get("disguised_rows"):
            limits.append(Condition("disguised_rows", eq(0), WARN))
        if "no_proba_share" in found.metrics:
            limits.append(Condition("no_proba_share", eq(0), WARN))
            limits.append(Condition("contradicting_rows", eq(0), WARN))
        if "invalid_label_rows" in found.metrics:
            limits.append(Condition("invalid_label_rows", eq(0), WARN))
        return limits

    def measure(self, ctx):
        said, sure = ctx.predictions.there(), ctx.predictions.with_proba()
        metrics = {"missing_share": float((~said).mean()), "missing_rows": int((~said).sum())}
        lacks = np.where(said, "", "prediction").astype(object)  # what each row lacks
        disguised = _in_disguise(ctx) if ctx.task == "classification" else []
        if ctx.task == "classification":
            hidden = pd.Series(ctx.predictions.raw()[0], dtype=object).isin(disguised).to_numpy()
            metrics["disguised_rows"] = int(hidden.sum())
            lacks[hidden] = "prediction"
        if ctx.predictions.raw()[1] is not None:
            unsure = said & ~sure
            if len(ctx.classes) > 2:  # of two, one half is a no
                tied = ctx.predictions.tied()
                metrics["undecided_rows"] = int((tied & ~said).sum())
                metrics["tied_rows"] = int((tied & said).sum())
            metrics["no_proba_share"] = float(unsure.mean())
            metrics["no_proba_rows"] = int(unsure.sum())
            lacks[unsure] = "probability"
            against = _against_probability(ctx) & (lacks == "")
            metrics["contradicting_rows"] = int(against.sum())
            lacks[against] = "class that fits"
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
        return Measured(metrics, rows, size=len(said), disguised=disguised)

    def show(self, found):
        metrics, blocks = found.metrics, []
        missing, unsure = metrics["missing_rows"], metrics.get("no_proba_rows", 0)
        invalid = metrics.get("invalid_label_rows", 0)
        summary = "Every row has a prediction."
        if missing:
            share = fmt_value(metrics["missing_share"], "pct")
            summary = f"{says(missing, 'row', 'have')} no prediction, {share} of all."
        if found.disguised:
            words = some([source(name) for name in found.disguised])
            many = says(metrics["disguised_rows"], "row", "have")
            looks = f"{many} a prediction that looks like a gap ({words})."
            summary = f"{summary} {looks}" if missing else looks
        if metrics.get("undecided_rows"):
            summary += f" In {plural(metrics['undecided_rows'], 'row')}, every class has the same "
            summary += "probability, so none of them is the answer."
        if metrics.get("tied_rows"):
            summary += f" In {plural(metrics['tied_rows'], 'row')}, two or more classes are "
            summary += "the most likely one, and the first of them counts."
        if unsure:
            summary += f" {says(unsure, 'row', 'have')} a prediction but no probability."
        against = metrics.get("contradicting_rows", 0)
        if against:
            summary += f" {says(against, 'row', 'have')} a class that the probability speaks "
            summary += "against."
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
        said = missing or found.disguised
        lacks = ("a prediction", said), ("a probability", unsure), ("a usable label", invalid)
        lacks = (*lacks, ("a class that fits", against))
        what = " or ".join(word for word, n in lacks if n)
        return Shown(summary, blocks, rows=f"Rows without {what}")

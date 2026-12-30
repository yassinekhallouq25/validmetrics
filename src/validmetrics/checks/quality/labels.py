"""Data quality of the label: conflicts, balance and gaps."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...calc.counts import rare_share
from ...calc.rows import mixed_up, most_by_chance, row_keys
from ...calc.segments import find_segments
from ...calc.values import as_str
from ...core import FAIL, WARN, Condition, Measured, Shown, eq, gte, lt, no_more_than_chance
from ...display import blocks as B
from ...display.examples import Rows, marked
from ...errors import Unavailable
from ...wording import BY_CHANCE, fmt_value, plural, says
from .base import DataCheck


class ConflictingLabels(DataCheck):
    name = "Conflicting labels"
    aka = "label noise"
    weight = 6
    question = "Do identical inputs carry different labels?"
    advice = (
        "Review how these rows were labelled. No model can get both answers right for the same "
        "input."
    )
    requires = ("label", "classification")
    finds_rows = True
    labels = {
        "conflict_share": ("Share of rows in conflict", "pct"),
        "conflict_groups": ("Conflicting groups", "int"),
        "prediction_conflict_share": ("Share of rows with conflicting predictions", "pct"),
    }

    def default_conditions(self, found):
        return [
            Condition("conflict_share", no_more_than_chance(0), WARN),
            Condition("conflict_share", no_more_than_chance(0.05), FAIL),
            Condition("prediction_conflict_share", eq(0), WARN),
        ]

    def measure(self, ctx):
        ds = ctx.current
        if not ds.has_values(ds.features):
            raise Unavailable("Needs a feature with values")
        df = ctx.labelled()
        keys = row_keys(df[ds.features]).to_numpy()
        y = pd.Series(as_str(df[ds.label]), index=np.flatnonzero(ctx.has_label()))
        same_input = y.groupby(keys)
        bad = y[same_input.transform("nunique") > 1]
        metrics = {
            "conflict_share": len(bad) / len(df),
            "conflict_groups": int((same_input.nunique() > 1).sum()),
            "prediction_conflict_share": None,
        }
        if ds.prediction is not None:
            # Stored predictions that differ for the same input point to a hidden feature or an
            # unstable model.
            predictions = df[ds.prediction]
            present = predictions.notna()
            if present.any():
                values = pd.Series(as_str(predictions[present]))
                counts = values.groupby(keys[present.to_numpy()]).transform("nunique")
                metrics["prediction_conflict_share"] = float((counts > 1).mean())
        no_value = {"prediction_conflict_share": "there is no prediction column"}
        if ds.prediction is not None:
            no_value["prediction_conflict_share"] = "no labelled row has a prediction"
        if not len(bad):
            return Measured(metrics, no_value=no_value, labels=bad.value_counts())
        other = row_keys(mixed_up(df[ds.features], ctx.seed)).to_numpy()
        differ = y.groupby(other).transform("nunique") > 1
        metrics["chance.conflict_share"] = most_by_chance(differ.to_numpy(), len(df))
        group = pd.Series(pd.factorize(keys)[0], index=y.index)[bad.index]
        rows = Rows(
            marked(bad.index, len(ds)),
            first=[ds.label],
            order=group.sort_values(kind="stable").index,  # rows with the same input together
            limit=6,
        )
        return Measured(metrics, rows, no_value=no_value, labels=bad.value_counts())

    def show(self, found):
        conflicts = found.metrics["prediction_conflict_share"]
        note = ""
        if conflicts:
            note = (
                f"Among labelled rows with predictions, {fmt_value(conflicts, 'pct')} "
                "have different predictions for identical inputs."
            )
        if found.labels.empty:
            return Shown(["Identical inputs always have the same label.", note])
        n, metrics = int(found.labels.sum()), found.metrics
        said = [f"{says(n, 'row', 'share')} inputs but not labels with another row."]
        if metrics["conflict_share"] <= metrics["chance.conflict_share"]:
            said.append(BY_CHANCE)
        items = [B.item(str(k), int(v)) for k, v in found.labels.head(12).items()]
        chart = B.bars("Labels found on conflicting rows", items, "int")
        return Shown([*said, note], [chart], rows="Rows with the same input and another label")


class ClassBalance(DataCheck):
    name = "Class balance"
    aka = "class imbalance"
    question = "Are the class proportions balanced?"
    advice = (
        "Avoid plain accuracy here. Report per-class recall, and consider class weights or "
        "collecting more examples. With a single class, there is nothing to learn or measure."
    )
    requires = ("label", "classification")
    labels = {
        "smallest_share": ("Smallest class share", "pct"),
        "classes": ("Classes", "int"),
        "smallest_count": ("Rows in the smallest class", "int"),
    }

    def default_conditions(self, found):
        least = gte(rare_share(found.metrics["classes"]))
        return [Condition("smallest_share", least, WARN), Condition("classes", gte(2), WARN)]

    def measure(self, ctx):
        label = ctx.labelled()[ctx.label]
        counts = pd.Series(as_str(label)).value_counts()
        share = counts / counts.sum()
        return Measured(
            {
                "smallest_share": float(share.min()),
                "classes": len(share),
                "smallest_count": int(counts.min()),
            },
            share=share,
        )

    def show(self, found):
        share = found.share
        rows, rarest = found.metrics["smallest_count"], fmt_value(float(share.min()), "pct")
        summary = f"The rarest class, {share.idxmin()}, has {plural(rows, 'row')}, which is "
        summary += f"{rarest} of those with a label."
        if len(share) == 1:
            summary = f"Every label is {share.index[0]}."
        items = [B.item(str(k), v) for k, v in share.tail(20).items()]
        title = "Share of rows by class"
        if len(share) > 20:
            title += " (20 least frequent)"
        return Shown(summary, [B.bars(title, items, "pct")])


class UnlabelledSegments(DataCheck):
    name = "Unlabelled groups"
    question = "Are labels missing more often for some kinds of rows?"
    advice = (
        "Label more rows from these groups. Otherwise the model never learns them, and scores do "
        "not cover them."
    )
    requires = ("label",)
    finds_rows = True
    labels = {
        "unlabelled_share": ("Share of rows without a label", "pct"),
        "worst_unlabelled_share": ("Unlabelled share in the worst group", "pct"),
        "excess": ("Worst group against all rows measured", "pct"),
    }

    def default_conditions(self, found):
        return [Condition("excess", lt(0.2), WARN)]

    def measure(self, ctx):
        gone, size = ctx.no_label().astype(float), len(ctx.current)
        share = float(gone.mean())
        if share == 1:
            raise Unavailable("No row has a label")
        metrics = {"unlabelled_share": share, "worst_unlabelled_share": share, "excess": 0.0}
        if share == 0:
            return Measured(metrics, groups=[])
        cols = ctx.frames.columns()
        if size < 200 or not cols:
            raise Unavailable("Needs at least 200 rows and one feature")
        order = np.random.default_rng(ctx.seed).permutation(size)[:20000]
        frame = ctx.frames.of()[cols].iloc[order]
        groups, overall = find_segments(frame, ctx.frames.kinds, gone[order], ctx.seed)
        groups = [q for q in groups if q.sure]
        if not groups:
            return Measured(metrics, groups=[])
        worst = groups[0].value
        metrics.update(worst_unlabelled_share=worst, excess=max(0.0, worst - overall))
        here = np.zeros(size, dtype=bool)
        for q in groups:
            here[order[q.inside]] = True
        columns = dict.fromkeys(ctx.frames.base(c) for q in groups for c in q.columns)
        rows = Rows(here & (gone == 1), first=list(columns))
        looked_at = len(order) if len(order) < size else None
        return Measured(metrics, rows, groups=groups, overall=overall, looked_at=looked_at)

    def show(self, found):
        share = found.metrics["unlabelled_share"]
        if share == 0:
            return Shown("Every row has a label.")
        if not found.groups:
            return Shown(
                f"{fmt_value(share, 'pct')} of rows have no label, and no group stands out. "
                "Small groups can go unnoticed."
            )
        top, overall = found.groups[0], found.overall
        worst, usual = fmt_value(top.value, "pct"), fmt_value(overall, "pct")
        items = [
            B.item(
                q.rule,
                q.value,
                flag=q.value - overall >= 0.2,
                low=max(0.0, q.value - 1.96 * q.error),
                high=min(1.0, q.value + 1.96 * q.error),
            )
            for q in found.groups
        ]
        note = (
            "Groups are found on half of the rows and measured on the other half, so that chance "
            f"does not make them look worse. In all rows, {fmt_value(share, 'pct')} have no label."
        )
        line = dict(line=overall, line_label="all rows measured", note=note)
        return Shown(
            f"{worst} of rows have no label where {top.rule}, against {usual} of all rows "
            "measured.",
            [B.bars("Unlabelled share by group", items, "pct", **line)],
            rows="Rows to label first",
            rows_note=f"Looked for in {found.looked_at:,} random rows." if found.looked_at else "",
        )

"""Data quality, row by row: repeats, and rows that don't fit with the rest."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.ensemble import IsolationForest

from ...calc.encode import encode
from ...calc.rows import mixed_up, most_by_chance, row_keys
from ...core import FAIL, WARN, Condition, Measured, Shown, lt, no_more_than_chance
from ...display import blocks as B
from ...display.examples import Rows, marked, row_names, spread_out
from ...errors import Unavailable
from ...wording import BY_CHANCE, fmt_value, says
from .base import DataCheck


class DuplicateRows(DataCheck):
    name = "Duplicate rows"
    aka = "data duplicates"
    certain = True
    question = "Are the same rows counted more than once?"
    advice = (
        "Drop the duplicates unless repeated rows are real events. They inflate metrics and can "
        "leak across a split."
    )
    finds_rows = True
    labels = {
        "duplicate_share": ("Share of duplicate rows", "pct"),
        "duplicate_rows": ("Duplicate rows", "int"),
    }

    def default_conditions(self, found):
        return [
            Condition("duplicate_share", no_more_than_chance(0.005), WARN),
            Condition("duplicate_share", no_more_than_chance(0.1), FAIL),
        ]

    def measure(self, ctx):
        ds = ctx.current
        if not ds.has_values(ds.features):
            raise Unavailable("Needs a feature with values")
        cols = ds.features + ([ds.label] if ds.label is not None else [])
        keys = row_keys(ds.df[cols])
        again = keys.duplicated().to_numpy()
        repeats = int(again.sum())
        metrics = {"duplicate_share": repeats / len(ds), "duplicate_rows": repeats}
        if not repeats:
            return Measured(metrics)
        other = row_keys(mixed_up(ds.df[cols], ctx.seed))
        metrics["chance.duplicate_share"] = most_by_chance(other.duplicated().to_numpy(), len(ds))
        sizes = keys.value_counts()
        place = pd.Series(np.arange(len(ds))).groupby(keys.to_numpy()).transform("first")
        return Measured(
            metrics,
            Rows(again, beside={"Same as row": lambda at: row_names(ds.df.index, place[at])}),
            copies=sizes[sizes > 1].value_counts().sort_index(),  # {copies: different rows}
            whole=self._are_whole(ds.df, again),
        )

    @staticmethod
    def _are_whole(df: pd.DataFrame, again: np.ndarray) -> bool:
        """Whether pandas finds the same ones. It looks at all columns, also those that are no
        features, such as an ID."""
        try:
            return np.array_equal(df.duplicated().to_numpy(), again)
        except TypeError:  # a column of lists
            return False

    def show(self, found):
        metrics = found.metrics
        if not metrics["duplicate_rows"]:
            return Shown("Every row is unique.")
        said = [f"{says(metrics['duplicate_rows'], 'row', 'repeat')} an earlier one."]
        if metrics["duplicate_share"] <= metrics["chance.duplicate_share"]:
            said.append(BY_CHANCE)
        chart = B.bars(
            "How often rows repeat",
            [B.item(f"{k} copies", int(v)) for k, v in found.copies.head(12).items()],
            "int",
            note="Number of distinct rows at each repeat count.",
        )
        fix = "df = df.drop_duplicates()" if found.whole else "df = df[~{rows}]"
        return Shown(said, [chart], rows="Rows that repeat an earlier one", fix=fix)


class UnusualRows(DataCheck):
    name = "Unusual rows"
    aka = "outlier sample detection, anomalies"
    question = "Are there rows that don't fit with the rest, even if each value looks fine alone?"
    advice = (
        "Look at these rows. They are often test records, damaged exports or a small group that "
        "needs a model of its own. Leave them out when they are no real cases."
    )
    finds_rows = True
    labels = {
        "unusual_share": ("Share of unusual rows", "pct"),
        "excess_share": ("Share of unusual rows beyond chance", "pct"),
        "unusual_rows": ("Unusual rows", "int"),
    }
    NORMAL = 0.005  # so many rows are unusual in any data

    def __init__(self, sample: int = 20000):
        super().__init__()
        self.sample = sample

    def default_conditions(self, found):
        return [Condition("excess_share", lt(0.015), WARN)]

    def measure(self, ctx):
        cols, size = ctx.frames.columns(), len(ctx.current)
        if not cols or size < 100:
            raise Unavailable("Needs at least 100 rows and one feature")
        now = ctx.sample(ctx.frames.of()[cols], self.sample)
        X = encode(now.reset_index(drop=True), ctx.frames.kinds).to_numpy()
        forest = IsolationForest(n_estimators=200, random_state=ctx.seed).fit(X)
        score = -forest.score_samples(X)
        odd = score > self._limit(forest, X, score, ctx.seed)
        # The same length and seed as for ``now``, so the same rows.
        place = ctx.sample(pd.Series(np.arange(size)), self.sample).to_numpy()
        n, share = int(odd.sum()), float(odd.mean())
        chance = bool(sps.binom.sf(n - 1, len(score), self.NORMAL) >= 0.01)
        rows = Rows(
            marked(place[odd], size),
            beside={"Score": spread_out(score, place, size)},
            order=place[np.argsort(-score)],
            limit=10,
        )
        return Measured(
            {
                "unusual_share": share,
                "excess_share": 0.0 if chance else share - self.NORMAL,
                "unusual_rows": n,
            },
            rows,
            chance=chance,
            looked_at=len(now),
            all_rows=size,
        )

    def show(self, found):
        n, share = found.metrics["unusual_rows"], found.metrics["unusual_share"]
        many = f"{says(n, 'row', 'hold')} an unusual combination of values"
        if not found.chance:
            summary = f"{many}, {fmt_value(share, 'pct')} of all."
        elif n:
            summary = f"{many}, which is normal for data of this size."
        else:
            summary = "No unusual rows."
        part = found.looked_at < found.all_rows
        note = f"Looked for in {found.looked_at:,} random rows." if part else ""
        return Shown(summary, rows="Most unusual rows", rows_note=note)

    def _limit(self, forest: IsolationForest, X: np.ndarray, score: np.ndarray, seed: int) -> float:
        """The score from which a row stands out from the rest because of how its values combine.

        When every column is shuffled on its own, the rows hold the same values in other
        combinations. A row that such rows hardly ever exceed is not just extreme in one column,
        or part of a skewed one.
        """
        q1, q3 = np.quantile(score, [0.25, 0.75])
        many = np.tile(X, (-(-5000 // len(X)), 1))
        shuffled = np.random.default_rng(seed).permuted(many, axis=0)
        rare = np.quantile(-forest.score_samples(shuffled), 1 - self.NORMAL)
        return float(max(rare, q3 + 2.5 * (q3 - q1)))

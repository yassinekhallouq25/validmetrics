"""Data quality, row by row: repeats, and rows that don't fit with the rest."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.ensemble import IsolationForest

from ...calc.dates import seconds
from ...calc.encode import encode
from ...calc.rows import mixed_up, most_by_chance, row_keys
from ...calc.values import as_str, with_places
from ...core import FAIL, WARN, Condition, Measured, Shown, eq, lt, no_more_than_chance
from ...display import blocks as B
from ...display.examples import Rows, marked, row_names, spread_out
from ...errors import Unavailable
from ...wording import BY_CHANCE, fmt_value, not_counted, says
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


class RepeatedIds(DataCheck):
    name = "Repeated IDs"
    aka = "duplicate keys, primary key, unique index"
    question = "Does an ID stand for more than one row?"
    advice = (
        "Find out where the second row comes from, such as a join that matched twice or a batch "
        "that was loaded again, and keep one of them."
    )
    requires = ("index",)
    finds_rows = True
    labels = {
        "repeated_id_rows": ("Rows that repeat an earlier ID", "int"),
        "repeated_id_share": ("Share of rows that repeat an earlier ID", "pct"),
    }
    MANY = 0.3  # of the rows. With more, an ID is meant to have several

    def default_conditions(self, found):
        return [] if found.usual else [Condition("repeated_id_rows", eq(0), WARN)]

    def measure(self, ctx):
        ds = ctx.current
        ids = with_places(ds.df[ds.index])
        if ids.empty:
            raise Unavailable("No row has an ID")
        key = pd.DataFrame({"id": as_str(ids.astype(object))}, index=ids.index)
        if ds.datetime is not None:  # a customer can come back on another day
            key["when"] = seconds(ds.df[ds.datetime]).to_numpy()[ids.index]
        again, any_id = key.duplicated(), key["id"].duplicated()
        first = pd.Series(key.index, key.index).groupby([key[c] for c in key], dropna=False)
        place = np.zeros(len(ds), dtype=int)
        place[key.index] = first.transform("first")
        n, usual = int(again.sum()), bool(any_id.mean() > self.MANY)
        beside = {"Same ID as row": lambda at: row_names(ds.df.index, place[at])}
        rows = Rows(marked(key.index[again], len(ds)), first=[ds.index], beside=beside)
        return Measured(
            {"repeated_id_rows": n, "repeated_id_share": n / len(ids)},
            rows if n and not usual else None,
            usual=usual,
            dated=ds.datetime is not None,
            later=int(any_id.sum()) - n,
            no_id=len(ds) - len(ids),
        )

    def show(self, found):
        n, lost = found.metrics["repeated_id_rows"], not_counted(found.no_id, "ID")
        if found.usual:
            share = "Most IDs have several rows, so they don't have to be unique here."
            return Shown([share, lost])
        same = " with the same date" if found.dated else ""
        summary = "Every ID has one row."
        if n:
            summary = f"{says(n, 'row', 'repeat')} an earlier ID{same}."
        elif found.later:
            back = says(found.later, "row", "have")
            summary = f"{back} the ID of an earlier one, with another date. That is fine for a "
            summary += "customer who came back, and wrong for the number of an order."
        fix = "df = df[~{rows}]" if n else ""
        return Shown([summary, lost], rows="Rows that repeat an earlier ID", fix=fix)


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

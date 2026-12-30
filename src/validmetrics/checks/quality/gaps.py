"""Data quality: values that are missing, or that stand for a missing value."""

from __future__ import annotations

from numbers import Number
from typing import NamedTuple, Optional

import numpy as np
import pandas as pd
from pandas.api import types as pt

from ...calc.counts import gaps_in, histogram, rare_share
from ...calc.dates import calendar, day_numbers, holds_dates, holds_days, stand_ins
from ...calc.kinds import NUM
from ...calc.placeholders import can_be_a_gap, can_be_a_name, codes, is_a_gap
from ...calc.values import as_str, distinct, finite, infinities, numbers, strings, with_places
from ...core import FAIL, WARN, Condition, Coverage, Measured, Shown, eq, lte
from ...data import Context
from ...display import blocks as B
from ...display.examples import Rows, marked
from ...errors import Unavailable
from ...snippets import replacing, source
from ...wording import fmt_own, fmt_value, plural, says, says_or_may, some
from .base import FEW, DataCheck, with_role


class MissingValues(DataCheck):
    name = "Missing values"
    aka = "percent of nulls, NaN, empty, gaps"
    weight = 7
    question = "How complete is each column?"
    advice = (
        "Find out why the values are missing before you fill them in. A column that is "
        "mostly empty is often better left out."
    )
    finds_rows = True
    labels = {
        "max_missing": ("Missing values in the worst column", "pct"),
        "columns_with_missing": ("Columns with gaps", "int"),
        "overall_missing": ("Share of all cells that are missing", "pct"),
        "empty_rows": ("Rows with no values at all", "int"),
        "rows_with_missing": ("Share of rows with a gap", "pct"),
        "empty_columns": ("Columns with no values at all", "int"),
        "missing": ("Missing share", "pct"),
        "missing_together": ("Columns that are always missing together", "int"),
    }
    MANY = 0.05  # from here on a column has a problem

    def default_conditions(self, found):
        return [
            Condition("max_missing", lte(self.MANY), WARN),
            Condition("max_missing", lte(0.5), FAIL),
            Condition("empty_rows", eq(0), WARN),
        ]

    def measure(self, ctx):
        cols = ctx.current.features
        if not cols:
            raise Unavailable("Needs a feature")
        gaps = gaps_in(ctx.current.df[cols])
        share = gaps.mean().sort_values(ascending=False, kind="stable")
        metrics = {
            "max_missing": float(share.iloc[0]),
            "columns_with_missing": int((share > 0).sum()),
            "overall_missing": float(share.mean()),
            "rows_with_missing": float(gaps.any(axis=1).mean()),
            "empty_rows": int(gaps.all(axis=1).sum()),
            "empty_columns": int((share == 1).sum()),
            **{f"missing.{c}": float(share[c]) for c in cols},
        }
        some = share[(share > 0) & (share < 1)].index
        together = self._together(gaps[some])
        metrics["missing_together"] = sum(len(names) for names, _ in together)
        rows = self._rows(gaps, share[share > 0]) if metrics["columns_with_missing"] else None
        return Measured(
            metrics, rows, share=share, together=together, shared=self._shared(gaps[some[:15]])
        )

    @staticmethod
    def _together(gaps: pd.DataFrame) -> list:
        """[(columns that miss a value in the same rows, how many rows)], such as all that came with
        a join. The rows don't have to be exactly the same."""
        groups: list = []
        for c in gaps:
            hit = gaps[c].to_numpy()
            if hit.sum() < 10:
                continue
            for names, first in groups:
                if (hit & first).sum() >= 0.98 * (hit | first).sum():
                    names.append(c)
                    break
            else:
                groups.append(([c], hit))
        groups = [(names, int(hit.sum())) for names, hit in groups if len(names) > 1]
        return sorted(groups, key=lambda g: -len(g[0]))

    @staticmethod
    def _shared(gaps: pd.DataFrame):
        """For each pair of columns, how often the second is missing where the first one is."""
        if gaps.shape[1] < 2:
            return None
        hit = gaps.to_numpy(dtype=float)
        return pd.DataFrame(hit.T @ hit / hit.sum(axis=0)[:, None], gaps.columns, gaps.columns)

    def _rows(self, gaps: pd.DataFrame, share: pd.Series) -> Rows:
        """The gaps in columns with a problem, or in all of them when there is none."""
        many = share[share > self.MANY]
        cells = {c: gaps[c].to_numpy() for c in (many if len(many) else share).index}
        rows = Rows.with_cells(len(gaps), cells)
        rows.hit |= gaps.all(axis=1).to_numpy()  # and rows with nothing in them
        return rows

    def show(self, found):
        gone = found.share[found.share > 0]
        if gone.empty:
            return Shown("No missing values.")
        said = {c: fmt_value(float(v), "pct") for c, v in gone.items()}
        notes = {
            str(c): [(f"{said[c]} of values are missing", v > self.MANY)] for c, v in gone.items()
        }
        items = [B.item(str(c), v, flag=v > self.MANY) for c, v in gone.head(25).items()]
        chart = B.bars("Missing share by column", items, "pct", features=True)
        have, worst = "has" if len(gone) == 1 else "have", gone.index[0]
        summary = (
            f"{len(gone)} of {plural(len(found.share), 'column')} {have} missing values. "
            f"The worst is {worst} at {said[worst]}."
        )
        if found.metrics["empty_rows"]:
            summary += f" {says(found.metrics['empty_rows'], 'row', 'hold')} nothing at all."
        joined, blocks = "", [chart]
        if found.together:
            names, rows = found.together[0]
            joined = f"{some(names)} are missing in the same {rows:,} rows, such as after a join "
            joined += "that found no match."
        if found.shared is not None:
            names = [str(c) for c in found.shared]
            axes = "Where this is missing", "so is this"
            title = "Columns that are missing together"
            blocks.append(
                B.matrix(title, names, names, found.shared.to_numpy(), "seq", "pct", *axes)
            )
        return Shown([summary, joined], blocks, notes, rows="Rows with a gap")


class _Disguised(NamedTuple):
    column: str
    share: float  # of the rows
    gaps: dict  # {what can only stand for a gap: how often}
    unsure: dict  # {what can mean something else as well: how often}


class HiddenMissing(DataCheck):
    """Your own words, codes and dates for a gap go in ``also``: ["tbd", 999, "1900-01-01"].

    The code to copy replaces those, and what can only stand for a gap, such as 'N/A'. A value that
    can mean something else, such as 'none', is for you to check.
    """

    name = "Disguised missing values"
    aka = "mixed nulls, placeholders, sentinel, NaN, gaps"
    weight = 6
    question = "Are gaps hidden behind values such as 'N/A', -999, 1900-01-01 or infinity?"
    advice = (
        "Turn these into real missing values when loading the data. Until then, models treat them "
        "as information, and many models stop at an infinite value."
    )
    finds_rows = True
    labels = {
        "hidden_share": ("Highest share of disguised gaps in a column", "pct"),
        "affected_columns": ("Columns affected", "int"),
    }

    def __init__(self, also=()):
        super().__init__()
        also = [also] if pt.is_scalar(also) else list(also)
        self.codes = [float(v) for v in also if isinstance(v, Number)]
        self.words = frozenset(as_str([v])[0].strip().casefold() for v in also)
        self.days = day_numbers(calendar(pd.Series(sorted(self.words), dtype=object)))

    def default_conditions(self, found):
        return [Condition("affected_columns", eq(0), WARN)]

    def measure(self, ctx):
        columns, cells, sure, unsure, left_out = [], {}, {}, {}, {}
        ds, size = ctx.current, len(ctx.current)
        looked_at = [*ds.features, *with_role(self, ds, "label", "datetime")]
        if not ds.has_values(looked_at):
            raise Unavailable("Needs a column with values")
        for c in looked_at:
            values = with_places(ds.df[c])
            hit = self._gaps(values)
            if len(hit) and _holds_names(ctx, c):
                hit, common = self._told_apart(values, hit)
                if len(common) and not len(hit):
                    left_out[c] = f"{', '.join(_counted(common))} can be a gap or a category"
            if len(hit):
                sides = hit["value"][hit["sure"]], hit["value"][~hit["sure"]]
                columns.append(_Disguised(str(c), len(hit) / size, *map(_counted, sides)))
                cells[c] = marked(hit.index, size)
                sure[c], unsure[c] = (some.drop_duplicates().tolist() for some in sides)
        most = max((c.share for c in columns), default=0.0)
        metrics = {"hidden_share": most, "affected_columns": len(columns)}
        rows = Rows.with_cells(size, cells) if columns else None
        coverage = Coverage("column", len(looked_at) - len(left_out), left_out)
        return Measured(metrics, rows, coverage, columns=columns, sure=sure, unsure=unsure)

    def show(self, found):
        if not found.columns:
            return Shown("No disguised gaps.")
        columns = sorted(found.columns, key=lambda c: -c.share)
        sure = sum(bool(c.gaps) for c in columns)
        what = "missing values behind other values"
        return Shown(
            [says_or_may(sure, len(columns) - sure, "column", "hide", what), self._zero(found)],
            [*self._chart(columns), self._table(columns, found.unsure)],
            {c.column: [(self._note(c), True)] for c in found.columns},
            rows="Rows with a disguised gap",
            fix=replacing({c: v for c, v in found.sure.items() if 0 < len(v) <= 20}, "np.nan"),
        )

    @staticmethod
    def _chart(columns: list) -> list:
        items = [B.item(c.column, c.share) for c in columns[:20]]
        title = "Share of rows with a disguised gap"
        return [B.bars(title, items, "pct", features=True)] if len(items) > 1 else []

    @staticmethod
    def _zero(found) -> str:
        names = [str(c) for c, values in found.unsure.items() if any(map(_is_zero, values))]
        return f"No other value comes near the 0 in {some(names)}." if names else ""

    @staticmethod
    def _table(columns: list, unsure: dict) -> dict:
        def listed(values: dict) -> str:
            return ", ".join(f"{k} ({v:,})" for k, v in list(values.items())[:5])

        cols = [("Column", "feature"), ("Share of rows", "pct")]
        rows, note = [[c.column, c.share] for c in columns], ""
        if any(c.gaps for c in columns):
            cols.append(("Values (rows)", "str"))
            rows = [[*r, listed(c.gaps)] for r, c in zip(rows, columns)]
        if any(c.unsure for c in columns):
            cols.append(("Check first (rows)", "str"))
            rows = [[*r, listed(c.unsure)] for r, c in zip(rows, columns)]
            some = list(dict.fromkeys(v for values in unsure.values() for v in values))
            some = [v for v in some if not _is_zero(v)][:5]
            note = "What to check first can have a meaning of its own, so there is no code that "
            note += "replaces it."
            if some:
                note += f" Where it is a gap, name it: HiddenMissing(also={source(some)})."
            zero = [c for c, values in unsure.items() if any(_is_zero(v) for v in values)]
            if zero:  # in other columns, 0 is a number like any other
                one = f"df[{source(zero[0])}]"
                note += f" No other value of the column comes near 0. If it is a gap: {one} = "
                note += f"{one}.replace(0, np.nan)."
        return B.table("Disguised gaps", cols, rows, note)

    @staticmethod
    def _note(c: _Disguised) -> str:
        if c.gaps:
            return f"Gaps hidden as {', '.join(list(c.gaps)[:3])}"
        return f"Has {', '.join(list(c.unsure)[:3])}, which can stand for a gap"

    def _gaps(self, s: pd.Series) -> pd.DataFrame:
        """What can stand for a gap, at its place in the column: the value, and whether it is sure,
        because it can be nothing else or is one of your own."""
        if s.empty or pt.is_bool_dtype(s):
            can = sure = np.zeros(len(s), dtype=bool)
        elif pt.is_datetime64_any_dtype(s):
            can, sure = self._dates(s)
        elif holds_days(s):  # numbers such as 20240301
            none = (s.isin(self.codes) | (s < 0)).to_numpy(dtype=bool, na_value=False)
            can, sure = (some | none for some in self._dates(s))
        elif pt.is_numeric_dtype(s):
            found = codes(finite(s))
            alone = [code for code, only in found.items() if only]
            sure = s.isin([*alone, *self.codes, *map(float, infinities(s))])
            can = sure | s.isin([*found])
        else:
            t = strings(s)
            can, sure = can_be_a_gap(t, self.words), is_a_gap(t, self.words)
            if holds_dates(t):
                dates = self._dates(t)
                can, sure = can | dates[0], sure | dates[1]
        return pd.DataFrame({"value": s, "sure": sure})[can]

    def _dates(self, s: pd.Series) -> tuple:
        """(dates that can stand for a gap, those of them that are sure)."""
        days = calendar(s)
        own = np.isin(day_numbers(days), self.days)
        return tuple(some | own for some in stand_ins(days))

    def _told_apart(self, values: pd.Series, hit: pd.DataFrame) -> tuple:
        """(what to report, the values that are as common as a category and can be the name of one).

        'none' can be a name, and so can the -1 of -1, 0 and 1. When a single category would be left
        without it, it is one for sure, and in neither of the two.
        """
        share, names = values.map(str).value_counts(normalize=True), hit["value"].map(str)
        maybe, others = self._can_be_names(values, hit), len(share) - names.nunique()
        if others < 2:
            return hit[~maybe], hit["value"].iloc[:0]
        rare = names.map(share) < rare_share(len(share))
        return hit[~maybe | rare], hit["value"][maybe & ~rare]

    @staticmethod
    def _can_be_names(values: pd.Series, hit: pd.DataFrame) -> pd.Series:
        """True for each of them that can be the name of a category."""
        value = hit["value"]
        if pt.is_numeric_dtype(value):
            names = (value == -1) & ({*finite(values)} <= {-1, 0, 1})
        else:
            names = can_be_a_name(strings(value))
        return names & ~hit["sure"]


class _Filled(NamedTuple):
    column: str
    value: float
    rows: int
    share: float
    next: int  # rows of the next most common value
    middle: str  # 'average' or 'median', when it is that of the others


class FilledGaps(DataCheck):
    """In a column where hardly any two rows are equal, one value that many rows share is no
    measurement. Zero, the lowest and the highest value are left alone, because many rows can really
    have those."""

    name = "Filled gaps"
    aka = "imputed values, default value, constant fill, mean imputation"
    question = "Does one value stand out in a column where all others are nearly unique?"
    advice = (
        "Ask whether this value was filled in where the real one is unknown. If so, turn it back "
        "into a gap, or add a column that says which rows were filled."
    )
    finds_rows = True
    labels = {
        "filled_columns": ("Columns with a value that looks filled in", "int"),
        "filled_share": ("Highest share of such a value among those of a column", "pct"),
        "common_columns": ("Columns where 0 or an end of the range stands out", "int"),
    }
    LEAST = 0.01  # of the values that are there
    TIMES = 8  # as common as the next most common value

    def default_conditions(self, found):
        return [Condition("filled_columns", eq(0), WARN)]

    def measure(self, ctx):
        ds, columns, cells = ctx.current, [], {}
        numeric = [c for c in ds.features if ctx.kinds[c] == NUM]
        if not numeric:
            raise Unavailable("Needs a feature with numbers")
        real, spread, left_out = {}, {}, {}
        for c in numeric:
            v = numbers(ds.df[c])
            known = v[np.isfinite(v)]
            if len(known) < 100 or len(np.unique(known)) < 50:
                few = "fewer than 100 values" if len(known) < 100 else "few different values"
                left_out[str(c)] = few
                continue
            found = self._stands_out(known)
            if not found:
                continue
            if found[0] in (0, known.min(), known.max()):
                real[str(c)] = found[0]
                continue
            columns.append(_Filled(str(c), *found))
            spread[str(c)] = histogram(pd.Series(known), None, NUM)
            cells[c] = v == found[0]
        columns.sort(key=lambda c: -c.share)
        most = columns[0].share if columns else 0.0
        return Measured(
            {"filled_columns": len(columns), "filled_share": most, "common_columns": len(real)},
            Rows.with_cells(len(ds), cells) if columns else None,
            Coverage("feature with numbers", len(numeric) - len(left_out), left_out),
            real=real,
            columns=columns,
            spread=spread,
        )

    def _stands_out(self, v: np.ndarray) -> Optional[tuple]:
        """(value, its rows, their share, rows of the next one, what middle it is), if there is."""
        known, rows = np.unique(v, return_counts=True)
        i = int(rows.argmax())
        value, top, after = float(known[i]), int(rows[i]), int(np.delete(rows, i).max())
        if top < max(10, self.LEAST * len(v), self.TIMES * after):
            return None
        rest, middle = v[v != value], ""
        for name, one in (("average", rest.mean()), ("median", np.median(rest))):
            if not middle and abs(one - value) < 0.02 * rest.std():
                middle = name
        return value, top, top / len(v), after, middle

    def show(self, found):
        each = [f"{fmt_own(v)} in {c}" for c, v in found.real.items()]
        real = f"Can be real, so not counted: {some(each)}." if each else ""
        if not found.columns:
            return Shown([f"No {'other ' if each else ''}value stands out.", real])
        top = found.columns[0]
        like = f", about the {top.middle} of all others" if top.middle else ""
        many = f"{fmt_own(top.value)} is in {plural(top.rows, 'row')} of {top.column}{like}."
        after = f" No other value is in more than {plural(top.next, 'row')}."
        head = [("Column", "feature"), ("Value", "str"), ("Rows", "int"), ("Share", "pct")]
        rows = [[c.column, fmt_own(c.value), c.rows, c.share] for c in found.columns]
        notes = {
            c.column: [(f"{fmt_own(c.value)} is in {plural(c.rows, 'row')}", True)]
            for c in found.columns
        }
        table = B.table("Values that stand out", head, rows)
        title = f"Values of {top.column}, where {fmt_own(top.value)} stands out"
        chart = B.dist(title, found.spread[top.column])
        return Shown([many + after, real], [chart, table], notes, rows="Rows with such a value")


def _is_zero(value) -> bool:
    return isinstance(value, Number) and value == 0


def _holds_names(ctx: Context, column) -> bool:
    """Whether a column has names for its values: the label of a classification, or few values."""
    if column == ctx.label:
        return ctx.task == "classification"
    return distinct(ctx.current.df[column]) <= FEW


def _counted(gaps: pd.Series) -> dict:
    """{how to write what stands for a gap: how often it is there}."""
    if pt.is_datetime64_any_dtype(gaps):
        return gaps.dt.strftime("%Y-%m-%d").value_counts().to_dict()
    if pt.is_numeric_dtype(gaps):
        endless = {np.inf: "infinity", -np.inf: "-infinity"}
        counts = gaps.astype(float).value_counts()
        return {
            endless.get(v) or (str(int(v)) if v.is_integer() else fmt_own(v)): int(n)
            for v, n in counts.items()
        }
    return {repr(k): int(n) for k, n in strings(gaps).value_counts().items()}

"""Data quality, column by column: what each one holds, and which ones hold a single value."""

from __future__ import annotations

from typing import NamedTuple

import pandas as pd

from ...calc.dates import first_and_last
from ...calc.describe import statistics
from ...calc.kinds import DATE, KIND_WORDS
from ...calc.values import name_of_gap, tally
from ...core import WARN, Condition, Measured, Shown, eq
from ...display import blocks as B
from ...errors import Unavailable
from ...snippets import dropping
from ...wording import plural, says
from ..shared.statistics import StatisticsCheck
from .base import DataCheck

_MANY = {"number": "numbers", "category": "categories", "text": "texts", "date": "dates"}
_IN_TABLE = ("missing", "unique", "mean", "std", "min", "max")


class ColumnProfile(StatisticsCheck, DataCheck):
    """Statistics of every column. ``StatisticsChange`` compares them with those of a reference."""

    name = "Column profile"
    aka = "columns info, describe, summary statistics"
    question = "What is in each column?"
    labels = {
        **StatisticsCheck.labels,
        "columns": ("Columns", "int"),
        "rows": ("Rows", "int"),
    }

    def measure(self, ctx):
        ds, frame = ctx.current, ctx.frames.of()
        metrics = {"rows": len(ds), "columns": len(ds.features)}
        texts = [c for c in frame if ctx.frames.base(c) != c]
        return Measured(
            metrics,
            columns=self._describe(metrics, ds.df, ds.features, ctx.kinds),
            texts=self._describe(metrics, frame, texts, ctx.frames.kinds),
            roles={
                "label": ds.label,
                "prediction": ds.prediction,
                "datetime": ds.datetime,
                "ID": ds.index,
            },
            dates=(None, None) if ds.datetime is None else first_and_last(ds.df[ds.datetime]),
        )

    def _describe(self, metrics: dict, df: pd.DataFrame, columns: list, kinds: dict):
        """One line per column. Its statistics become metrics too."""
        lines = []
        for c in columns:
            # A date can be stored as a number, but the average of 20240301 and the like is none.
            stats = statistics(df[c].astype(object) if kinds[c] == DATE else df[c], self.quantiles)
            metrics.update({f"{k}.{c}": v for k, v in stats.items()})
            if kinds[c] == DATE:
                stats["min"], stats["max"] = first_and_last(df[c])
            lines.append([str(c), kinds[c], *(stats.get(k) for k in _IN_TABLE)])
        return pd.DataFrame(lines, columns=["column", "kind", *_IN_TABLE])

    def show(self, found):
        rows, texts = (
            [[c, KIND_WORDS[kind], *stats] for c, kind, *stats in table.itertuples(index=False)]
            for table in (found.columns, found.texts)
        )
        kinds = pd.Series([r[1] for r in rows], dtype=object).value_counts()
        mix = ", ".join(f"{n} {k if n == 1 else _MANY[k]}" for k, n in kinds.items())
        summary = f"{found.metrics['rows']:,} rows and {plural(len(rows), 'feature')}: {mix}."
        spread = [("Mean", "num"), ("Spread", "num"), ("Lowest", "num"), ("Highest", "num")]
        head = [("Column", "feature"), ("Type", "str"), ("Missing", "pct"), ("Distinct", "int")]
        blocks = [B.table("Columns", [*head, *spread], rows, limit=200)]
        if texts:
            short = [[t[0], *t[4:]] for t in texts]
            blocks.append(
                B.table("Texts in numbers", [("Property", "feature"), *spread], short, limit=100)
            )
        first, last = found.dates
        words = {"datetime": f"datetime, {first} to {last}"} if first else {}
        roles = [
            [str(column), words.get(role, role)]
            for role, column in found.roles.items()
            if column is not None
        ]
        if roles:
            blocks.append(
                B.table("Columns with a role", [("Column", "str"), ("Role", "str")], roles)
            )
        return Shown(summary, blocks)


class _Main(NamedTuple):
    """The most common value of a column."""

    column: str
    value: str
    share: float
    missing: float


class ConstantColumns(DataCheck):
    name = "Constant columns"
    aka = "is single value"
    weight = 3
    question = "Do any columns hold a single value, or nearly so?"
    advice = (
        "Drop these columns. If one used to vary, look for a data source that stopped updating. "
        "Where a gap stands for 'no', write 'no' instead."
    )
    labels = {
        "constant_columns": ("Constant columns", "int"),
        "one_value_or_gap": ("Columns with a single value and gaps", "int"),
        "almost_constant_columns": ("Almost constant columns", "int"),
    }

    def __init__(self, almost: float = 0.995):
        super().__init__()
        self.almost = almost

    def default_conditions(self, found):
        return [
            Condition("constant_columns", eq(0), WARN),
            Condition("one_value_or_gap", eq(0), WARN),
        ]

    def measure(self, ctx):
        if not ctx.current.features:
            raise Unavailable("Needs a feature")
        same, gaps, almost, useless = [], [], [], []
        for c in ctx.current.features:
            value, share, missing, others = self._main_value(ctx.current.df[c])
            main = _Main(str(c), value, share, missing)
            if share == 1:
                same.append(main)
                useless.append(c)
            elif others == 0:
                gaps.append(main)
            # In a large table a rare flag is still useful, so ask for few exceptions as well as a
            # high share.
            elif share >= self.almost and others < 50:
                almost.append(main)
        metrics = {
            "constant_columns": len(same),
            "one_value_or_gap": len(gaps),
            "almost_constant_columns": len(almost),
        }
        return Measured(metrics, same=same, gaps=gaps, almost=almost, useless=useless)

    def show(self, found):
        same, gaps, almost = found.same, found.gaps, found.almost
        rows = [list(r) for g in (same, gaps, almost) for r in sorted(g, key=lambda r: -r.share)]
        if not rows:
            return Shown("Every column varies.")
        said = [
            f"{says(len(g), 'column', 'hold')} {what}: {', '.join(r.column for r in g[:5])}."
            for g, what in ((same, "a single value"), (gaps, "one value or nothing"))
            if g
        ]
        if not said:
            many = "1 column hardly varies"
            said = [f"{many if len(almost) == 1 else f'{len(almost)} columns hardly vary'}."]
        cols = [
            ("Column", "feature"),
            ("Main value", "str"),
            ("Share of rows", "pct"),
            ("Missing", "pct"),
        ]
        notes = {
            **{r.column: [("Holds a single value", True)] for r in same},
            **{r.column: [("Holds one value or nothing", True)] for r in gaps},
            **{r.column: [("Hardly varies", False)] for r in almost},
        }
        table = B.table("Columns that hardly vary", cols, rows)
        return Shown(" ".join(said), [table], notes, fix=dropping(found.useless))

    @staticmethod
    def _main_value(s: pd.Series) -> tuple:
        """(most common value, its share of the rows, share of gaps, rows with another value).

        A gap counts as a value of its own, unless the rest of the column holds only one.
        """

        def count(dropna):
            counts = tally(s, dropna=dropna)
            return counts[counts > 0]  # unused levels of a pandas category

        missing = float(s.isna().mean())
        if 0 < missing < 1:
            present = count(dropna=True)
            if len(present) == 1:
                return str(present.index[0]), 1 - missing, missing, 0
        counts = count(dropna=False)
        top, is_gap = int(counts.iloc[0]), counts.index.isna()[0]
        value = name_of_gap(map(str, counts.index)) if is_gap else str(counts.index[0])
        return value, top / len(s), missing, len(s) - top

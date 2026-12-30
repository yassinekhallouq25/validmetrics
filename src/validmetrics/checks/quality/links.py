"""Data quality: columns that go together, up to exact copies."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from typing import Iterator, NamedTuple, Optional

import numpy as np
import pandas as pd

from ...calc.relations import associations
from ...calc.rows import row_keys
from ...calc.storage import in_full
from ...calc.values import EXACT, changed_as_numbers, distinct, is_number
from ...core import WARN, Condition, Coverage, Measured, Shown, eq
from ...display import blocks as B
from ...display.examples import pairs_to_draw
from ...errors import Unavailable
from ...snippets import dropping
from ...wording import fmt_value, plural, says
from ..shared.links import how_measured
from .base import DataCheck


class _Coded(NamedTuple):
    """The values of a column, written so that they can be compared with those of another."""

    values: np.ndarray  # a number for each, the same for 1, 1.0 and "1"
    codes: np.ndarray  # numbered in the order of appearance
    distinct: int

    @classmethod
    def of(cls, s: pd.Series) -> _Coded:
        s = in_full(s)
        if not is_number(s) and s.dtype.kind != "M":
            s = cls._as_numbers(s)
        values = row_keys(s.to_frame()).to_numpy()
        codes, known = pd.factorize(values)
        return cls(values, codes, len(known))

    @staticmethod
    def _as_numbers(s: pd.Series) -> pd.Series:
        """Numbers, for a column that has them as text. It stays as it is when that would lose
        something: 1 and 01 can be two codes, and so can 1.1 and 1.10."""
        try:
            v = s.astype(object).where(s.notna(), np.nan).to_numpy().astype(float)
        except (TypeError, ValueError):
            return s
        if not np.array_equal(np.isnan(v), s.isna()):
            return s
        long = np.abs(np.nan_to_num(v)).max() >= EXACT  # a float would lose digits
        now = _long_numbers(s) if long else pd.Series(v, index=s.index)
        if now is None:
            return s
        return s if changed_as_numbers(s, now).any() or distinct(now) < distinct(s) else now

    @property
    def content(self) -> np.ndarray:
        """What a copy has in common with it: the same groups, whatever they are called. They prove
        nothing where nearly every value is different."""
        return self.codes if self.distinct <= 0.5 * len(self.codes) else self.values

    @property
    def can_be_close(self) -> bool:
        """Whether nearly equal is worth telling. Two rare classes are both 0 in most rows."""
        return self.distinct > 20

    def same_as(self, other: _Coded) -> float:
        """The share of rows with the same value, where a copy has 1."""
        if np.array_equal(self.content, other.content):
            return 1.0
        return float((self.values == other.values).mean())


def _long_numbers(s: pd.Series) -> Optional[pd.Series]:
    """Whole numbers with all of their digits, such as long IDs that came as text. None when they
    are too long for that."""
    try:
        whole = [None if gap else int(Decimal(str(v))) for v, gap in zip(s, s.isna())]
        most = max(v for v in whole if v is not None)
        return pd.Series(whole, s.index, "UInt64" if most >= 2**63 else "Int64")
    except (ArithmeticError, TypeError, ValueError):
        return None


def _worth_comparing(coded: dict, seed: int) -> Iterator[tuple]:
    """(column, the ones before it that it may repeat), without a look at every two of them.

    A copy has the same content. One with a few changes has the same values in most of the 2,000
    rows that are looked at here.
    """
    names, before = list(coded), defaultdict(list)
    rows = np.random.default_rng(seed).permutation(len(coded[names[0]].values))[:2000]
    few = np.stack([c.values[rows] for c in coded.values()])
    for i, c in enumerate(coded.values()):
        found = before[hash(c.content.tobytes())]
        near = (few[:i] == few[i]).mean(axis=1) > 0.97 if c.can_be_close else np.array([])
        yield names[i], [names[j] for j in sorted({*found, *np.flatnonzero(near)})]
        found.append(i)


def _exact_copy(a: pd.Series, b: pd.Series) -> bool:
    """Whether two columns hold the same values, however they are stored: 1 is 1.0 too. The names
    for the codes of another column are no copy, and in a mix of types, True is not 1."""
    if not np.array_equal(_Coded.of(a).values, _Coded.of(b).values):
        return False
    if not a.dtype == b.dtype == object:
        return True
    return all(isinstance(x, bool) == isinstance(y, bool) for x, y in zip(a, b))


class _Repeat(NamedTuple):
    column: str
    repeated_by: str
    relationship: str
    same: float  # share of the rows


class DuplicateColumns(DataCheck):
    name = "Duplicate columns"
    aka = "identical columns"
    question = "Do two columns hold exactly the same data?"
    advice = "Drop one of each pair with the same values. Of the others, look at the meaning first."
    labels = {
        "duplicate_columns": ("Columns that repeat another", "int"),
        "equivalent_columns": ("Columns with the same grouping", "int"),
        "almost_duplicate_columns": ("Columns that nearly repeat another", "int"),
    }

    def default_conditions(self, found):
        return [Condition("duplicate_columns", eq(0), WARN)]

    def measure(self, ctx):
        df = ctx.current.df[ctx.current.features]
        some, coded = ctx.sample(df, 20000), {}
        for c in df.columns:
            one = _Coded.of(some[c])
            if one.distinct > 1:
                coded[c] = one
        if len(coded) < 2:
            raise Unavailable("Needs at least two features that vary")
        repeats, useless = [], []
        for a, others in _worth_comparing(coded, ctx.seed):
            best = None
            for b in others:
                same = coded[a].same_as(coded[b])
                if same >= 0.99 and len(some) < len(df):
                    same = _Coded.of(df[a]).same_as(_Coded.of(df[b]))
                if same == 1 and _exact_copy(ctx.current.given[a], ctx.current.given[b]):
                    best = _Repeat(str(b), str(a), "Same values", same)
                    useless.append(a)
                    break
                if same == 1 and (best is None or best.same < 1):
                    best = _Repeat(str(b), str(a), "Same grouping", same)
                elif same >= 0.99 and coded[a].can_be_close and (best is None or same > best.same):
                    best = _Repeat(str(b), str(a), "Nearly equal", same)
            if best is not None:
                repeats.append(best)
        repeats.sort(key=lambda r: -r.same)
        equivalent = sum(r.relationship == "Same grouping" for r in repeats)
        metrics = {
            "duplicate_columns": len(useless),
            "equivalent_columns": equivalent,
            "almost_duplicate_columns": len(repeats) - len(useless) - equivalent,
        }
        return Measured(metrics, repeats=repeats, useless=useless)

    def show(self, found):
        repeats, exact = found.repeats, found.metrics["duplicate_columns"]
        if not repeats:
            return Shown("No column repeats another.")
        parts = []
        if exact:
            parts.append(f"{says(exact, 'column', 'repeat')} another one.")
        equivalent = found.metrics["equivalent_columns"]
        if equivalent:
            parts.append(
                f"{says(equivalent, 'column', 'group')} rows like another column. "
                "Their values or meanings may differ."
            )
        near = found.metrics["almost_duplicate_columns"]
        if near:
            parts.append(f"{plural(near, 'column')} almost the same as another.")
        cols = [
            ("Column", "feature"),
            ("Related column", "feature"),
            ("Relationship", "str"),
            ("Match", "pct"),
        ]
        notes = {r.repeated_by: [(f"{r.relationship} ({r.column})", True)] for r in repeats}
        table = B.table("Matching columns", cols, [list(r) for r in repeats])
        return Shown(" ".join(parts), [table], notes, fix=dropping(found.useless))


class _Link(NamedTuple):
    feature: str
    other: str
    correlation: float


class CorrelatedFeatures(DataCheck):
    name = "Correlated features"
    aka = "feature feature correlation, redundant features"
    weight = 2
    question = "Which features go together, and are any of them nearly the same?"
    advice = (
        "Keep one feature from each pair that is nearly the same. The others make importances "
        "unreliable and add upkeep."
    )
    labels = {
        "redundant_pairs": ("Pairs above the limit", "int"),
        "max_correlation": ("Strongest correlation", "num"),
    }

    def __init__(self, limit: float = 0.95, max_columns: int = 60):
        super().__init__()
        self.limit, self.max_columns = limit, max_columns

    def default_conditions(self, found):
        return [Condition("redundant_pairs", eq(0), WARN)]

    def measure(self, ctx):
        frame, kinds = ctx.frames.of(), ctx.frames.kinds
        plain = [c for c in ctx.frames.columns() if ctx.frames.base(c) == c]
        vary = [c for c in plain if distinct(frame[c]) > 1]
        if len(vary) < 2:
            raise Unavailable("Needs at least two features that vary")
        cols = vary[: self.max_columns]
        links = associations(ctx.sample(frame[cols], 10000), kinds)
        i, j = np.triu_indices(len(cols), 1)
        left_out = dict.fromkeys(vary[len(cols) :], f"only the first {len(cols)} are")
        for a, b in zip(i, j):
            if np.isnan(links[a, b]):
                left_out[f"{cols[a]} and {cols[b]}"] = "too few rows have both"
        seen, every = int(np.isfinite(links[i, j]).sum()), len(vary) * (len(vary) - 1) // 2
        strength = np.nan_to_num(np.abs(links[i, j]))
        ranked = [
            _Link(str(cols[i[k]]), str(cols[j[k]]), float(links[i[k], j[k]]))
            for k in np.argsort(-strength)
        ]
        pairs = ranked[: int((strength > self.limit).sum())]
        # The most connected ones fit in a picture, in their original order.
        others = np.nan_to_num(np.abs(links) - np.eye(len(links))).max(axis=1)
        drawn = [cols[k] for k in np.sort(np.argsort(-others, kind="stable")[:24])]
        sample = {"current": frame[drawn]}
        return Measured(
            {"redundant_pairs": len(pairs), "max_correlation": float(strength.max())},
            coverage=Coverage("pair", seen, left_out, every),
            correlations=pd.DataFrame(links, cols, cols),
            pairs=pairs,
            strongest=ranked[0],
            useless=self._useless(cols, pairs),
            kinds={c: kinds[c] for c in cols},
            drawn=drawn,
            sample=pairs_to_draw(sample, kinds, seed=ctx.seed) if ctx.examples else None,
        )

    @staticmethod
    def _useless(cols: list, pairs: list) -> list:
        """One of each pair, unless one of the two goes already."""
        extra: set = set()
        for a, b, _ in pairs:
            if not {a, b} & extra:
                extra.add(b)
        return [c for c in cols if str(c) in extra]

    def show(self, found):
        blocks, notes, pairs = [self._matrix(found)], {}, found.pairs
        if pairs:
            head = [("Feature", "feature"), ("Nearly the same as", "feature")]
            rows = [list(p) for p in pairs]
            blocks.append(B.table("Nearly the same", [*head, ("Correlation", "num")], rows))
        for a, b, _ in pairs:
            notes.setdefault(a, []).append((f"Nearly the same as {b}", True))
            notes.setdefault(b, []).append((f"Nearly the same as {a}", True))
        many = "pairs of features"
        summary = f"No pair of features exceeds a correlation of {self.limit}."
        if pairs:
            exceed = says(len(pairs), "pair of features", "exceed", many)
            summary = f"{exceed} a correlation of {self.limit}."
        elif found.metrics["max_correlation"] > 0:
            a, b, link = found.strongest
            summary += f" The strongest is {fmt_value(link)}, between {a} and {b}."
        return Shown(summary, blocks, notes, fix=dropping(found.useless))

    def _matrix(self, found) -> dict:
        values = found.correlations.loc[found.drawn, found.drawn].to_numpy()
        names = [str(c) for c in found.drawn]
        same = np.argwhere(np.nan_to_num(np.abs(values) - np.eye(len(values))) > self.limit)
        note = how_measured([found.kinds[c] for c in found.drawn])
        return B.matrix(
            "Correlation matrix",
            names,
            names,
            values,
            "div",
            marks=same,
            pairs=found.sample,
            note=f"Outlined: above the limit. {note}" if len(same) else note,
        )

"""Data quality: columns that go together, up to exact copies."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from ...calc.relations import associations
from ...calc.values import distinct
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

    codes: np.ndarray  # numbered in the order of appearance
    values: np.ndarray
    distinct: int

    @classmethod
    def of(cls, s: pd.Series) -> _Coded:
        t = s.astype(object).where(s.notna(), None).map(cls._plain)
        codes = pd.factorize(t)[0]
        return cls(codes, t.fillna("\0").to_numpy(), len(np.unique(codes)))

    @staticmethod
    def _plain(v):
        """1 and 1.0 count as the same value."""
        if v is None:
            return v
        return str(float(v)) if isinstance(v, (int, float)) else str(v)

    def same_as(self, other: _Coded) -> float:
        """The share of rows with the same value, or 1 when the same groups go by other names. That
        proves nothing for columns where nearly every value is different."""
        if self.distinct <= 0.5 * len(self.codes) and (self.codes == other.codes).all():
            return 1.0
        return float((self.values == other.values).mean())


class _Repeat(NamedTuple):
    column: str
    repeated_by: str
    same: float  # share of the rows


class DuplicateColumns(DataCheck):
    name = "Duplicate columns"
    aka = "identical columns"
    question = "Do two columns hold exactly the same data?"
    advice = "Drop one of each pair."
    labels = {
        "duplicate_columns": ("Columns that repeat another", "int"),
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
        repeats, useless, names = [], [], list(coded)
        for i, a in enumerate(names):
            for b in names[:i]:
                same = coded[a].same_as(coded[b])
                if same >= 0.99 and len(some) < len(df):  # look at the other rows too
                    same = _Coded.of(df[a]).same_as(_Coded.of(df[b]))
                if same == 1 or same >= 0.99 and coded[a].distinct > 20:
                    repeats.append(_Repeat(str(b), str(a), same))
                    if same == 1:
                        useless.append(a)
                    break
        repeats.sort(key=lambda r: -r.same)
        metrics = {
            "duplicate_columns": len(useless),
            "almost_duplicate_columns": len(repeats) - len(useless),
        }
        return Measured(metrics, repeats=repeats, useless=useless)

    def show(self, found):
        repeats, exact = found.repeats, found.metrics["duplicate_columns"]
        if not repeats:
            return Shown("No column repeats another.")
        if exact:
            summary = f"{says(exact, 'column', 'repeat')} another one."
        else:
            summary = f"{plural(len(repeats), 'column')} almost the same as another."
        cols = [("Column", "feature"), ("Repeated by", "feature"), ("Same rows", "pct")]
        notes = {r.repeated_by: [(f"Repeats {r.column}", True)] for r in repeats}
        table = B.table("Matching columns", cols, [list(r) for r in repeats])
        return Shown(summary, [table], notes, fix=dropping(found.useless))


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

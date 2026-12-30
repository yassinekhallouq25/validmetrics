"""Data quality: columns that belong together, such as a total and its parts."""

from __future__ import annotations

from itertools import combinations
from typing import Any, NamedTuple

import numpy as np

from ...calc.dates import seconds
from ...calc.kinds import DATE, NUM
from ...calc.values import numbers
from ...core import WARN, Condition, Measured, Shown, eq
from ...display import blocks as B
from ...display.examples import Rows
from ...errors import Unavailable
from ...wording import fmt_value, plural, says
from .base import DataCheck, with_role


class _Rule(NamedTuple):
    text: str
    columns: list
    broken: np.ndarray  # True for the rows that break it
    known: int  # rows that have all values

    @property
    def share(self) -> float:
        return float(self.broken.sum() / self.known)


class BrokenRules(DataCheck):
    """Looks for rules that nearly all rows follow: one number is the sum or the product of two
    others, or one date is never before another one. Rows that break such a rule are errors.

    For a rule that you know, use ``RowRules``. It also finds one that many rows break.
    """

    name = "Columns that don't fit together"
    aka = "consistency, total is not the sum, end before start, cross field validation"
    question = "Do some rows break a rule that all others follow, such as total = net + tax?"
    advice = (
        "Look at these rows in the source. One of the columns was changed or read wrongly, and "
        "the others can tell what it should be."
    )
    finds_rows = True
    labels = {
        "broken_rules": ("Rules that some rows break", "int"),
        "broken_share": ("Highest share of rows that break one", "pct"),
    }
    MOST = 0.2  # of the rows can break a rule. With more, it is none
    COLUMNS = 25  # of numbers to look at

    def default_conditions(self, found):
        return [Condition("broken_rules", eq(0), WARN)]

    def measure(self, ctx):
        ds = ctx.current
        amounts = {c: numbers(ds.df[c]) for c in ds.features if ctx.kinds[c] == NUM}
        amounts = {c: v for c, v in amounts.items() if len(np.unique(v[np.isfinite(v)])) > 5}
        amounts = dict(list(amounts.items())[: self.COLUMNS])
        days = [c for c in ds.features if ctx.kinds[c] == DATE]
        days = list(dict.fromkeys([*days, *with_role(self, ds, "datetime")]))
        when = {c: seconds(ds.df[c]).to_numpy(dtype=float) for c in days}
        if len(ds) < 100 or len(amounts) < 3 and len(when) < 2:
            raise Unavailable("Needs 100 rows, and three columns of numbers or two of dates")
        order = np.random.default_rng(ctx.seed).permutation(len(ds))
        rules = [*self._sums(amounts, order), *self._orders(when, order)]
        rules.sort(key=lambda r: -r.share)
        followed, broken = len(rules), [r for r in rules if r.broken.any()]
        cells: dict = {}
        for r in broken:
            for c in r.columns:
                cells[c] = cells.get(c, False) | r.broken
        return Measured(
            {"broken_rules": len(broken), "broken_share": broken[0].share if broken else 0.0},
            Rows.with_cells(len(ds), cells) if broken else None,
            rules=broken,
            followed=followed,
        )

    def _sums(self, amounts: dict, order: np.ndarray) -> list:
        """The rules c = a + b and c = a * b."""
        some, rules = order[:300], []
        for c, z in amounts.items():
            off = _tolerance(z)
            for a, b in combinations([k for k in amounts if k != c], 2):
                x, y = amounts[a], amounts[b]
                for sign, does in (("+", np.add), ("*", np.multiply)):
                    if self._fits(does(x[some], y[some]), z[some], off[some]) < 0.7:
                        continue
                    made = does(x, y)
                    if self._fits(made, z, off) < 1 - self.MOST:
                        continue
                    # With other rows of one part it must not fit, or that one hardly matters.
                    if any(
                        self._fits(does(*parts), z, off) > 0.5
                        for parts in ((x[order], y), (x, y[order]))
                    ):
                        continue
                    known = np.isfinite(made) & np.isfinite(z)
                    wrong = known & (np.abs(made - z) > off)
                    text = f"{c} = {a} {sign} {b}"
                    rules.append(_Rule(text, [c, a, b], wrong, int(known.sum())))
        return rules

    @staticmethod
    def _fits(made: np.ndarray, z: np.ndarray, off: np.ndarray) -> float:
        known = np.isfinite(made) & np.isfinite(z)
        if known.sum() < 50:
            return 0.0
        return float((np.abs(made - z)[known] <= off[known]).mean())

    def _orders(self, when: dict, order: np.ndarray) -> list:
        """The rules that a date is never before another one."""
        rules = []
        for one, two in combinations(when, 2):
            for a, b in ((one, two), (two, one)):
                known = np.isfinite(when[a]) & np.isfinite(when[b])
                gap = when[b] - when[a]
                wrong = known & (gap < 0)
                share = wrong.sum() / max(1, known.sum())
                if known.sum() < 100 or share > 0.1 or not (gap[known] > 0).any():
                    continue
                mixed = when[b] - when[a][order]
                mixed = mixed[np.isfinite(mixed)]
                if (mixed < 0).mean() < max(0.02, 3 * share):
                    continue  # one is simply about a later time
                # Dates that only tend to follow each other thin out towards zero. A rule cuts.
                width = np.quantile(gap[known & (gap > 0)], 0.1)
                below = (known & (gap < 0) & (gap >= -width)).sum()
                above = (known & (gap > 0) & (gap <= width)).sum()
                if below > 0.2 * above:
                    continue
                rules.append(_Rule(f"{b} is not before {a}", [a, b], wrong, int(known.sum())))
        return rules

    def show(self, found):
        rules = found.rules
        if not rules:
            said = "No rule between columns is broken."
            if found.followed:
                said = f"All rows follow {plural(found.followed, 'rule')} between columns."
            return Shown(said)
        top = rules[0]
        rest = fmt_value(1 - top.share, "pct")
        many = says(int(top.broken.sum()), "row", "break")
        summary = f"{many} the rule {top.text}, which {rest} follow."
        head = [("Rule", "str"), ("Rows that break it", "int"), ("Share", "pct")]
        rows = [[r.text, int(r.broken.sum()), r.share] for r in rules]
        notes: dict[Any, list] = {}
        for r in rules:
            for c in r.columns:
                notes.setdefault(str(c), []).append((f"Breaks {r.text} in some rows", True))
        table = B.table("Rules that some rows break", head, rows)
        return Shown(summary, [table], notes, rows="Rows that break a rule")


def _tolerance(z: np.ndarray) -> np.ndarray:
    """How far each total can be from what its parts make, because all of them were rounded."""
    v = z[np.isfinite(z)][:1000]
    size = np.abs(v).max() or 1.0
    for digits in range(5):
        if np.allclose(v, np.round(v, digits), rtol=0, atol=1e-9 * size):
            return np.full(len(z), (1.01 if digits else 0.51) * 10.0**-digits)
    return 1e-6 * np.abs(z)

"""Data quality: columns that belong together, such as a total and its parts."""

from __future__ import annotations

from itertools import combinations
from typing import Any, NamedTuple, Optional

import numpy as np

from ...calc.dates import meant
from ...calc.kinds import DATE, NUM
from ...calc.values import numbers
from ...core import WARN, Condition, Coverage, Measured, Shown, eq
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
    does: Any = None  # what makes the first column of the other two, when they are numbers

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
        "rules_found": ("Rules that most rows follow", "int"),
    }
    MOST = 0.2  # of the rows can break a rule. With more, it is none
    COLUMNS = 100  # of numbers to look at

    def default_conditions(self, found):
        # Without a rule, there is nothing to break, and that is no reason to pass.
        return [Condition("broken_rules", eq(0), WARN)] if found.followed else []

    def measure(self, ctx):
        ds = ctx.current
        amounts = {c: numbers(ds.df[c]) for c in ds.features if ctx.kinds[c] == NUM}
        left_out = {}
        for c, v in list(amounts.items()):
            known = v[np.isfinite(v)]
            why = "few different values" if len(np.unique(known)) <= 5 else ""
            why = "fewer than 100 values" if len(known) < 100 else why
            if why:
                left_out[str(c)] = why
                del amounts[c]
        for c in list(amounts)[self.COLUMNS :]:
            left_out[str(c)] = f"more than {self.COLUMNS} columns of numbers"
            del amounts[c]
        days = [c for c in ds.features if ctx.kinds[c] == DATE]
        days = list(dict.fromkeys([*days, *with_role(self, ds, "datetime")]))
        when = {c: meant(ds.df[c]).to_numpy(dtype=float) for c in days}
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
            {
                "broken_rules": len(broken),
                "broken_share": broken[0].share if broken else 0.0,
                "rules_found": followed,
            },
            Rows.with_cells(len(ds), cells) if broken else None,
            Coverage("column of numbers or dates", len(amounts) + len(when), left_out),
            rules=broken,
            followed=followed,
            dots=self._dots(broken, amounts, order) if ctx.examples else None,
        )

    @staticmethod
    def _dots(broken: list, amounts: dict, order: np.ndarray) -> Optional[tuple]:
        """(what the parts make, the total, rows that follow the rule, rows that break it) for the
        first rule about numbers."""
        rule = next((r for r in broken if r.does), None)
        if rule is None:
            return None
        c, a, b = (amounts[k] for k in rule.columns)
        both = np.column_stack([rule.does(a, b), c])
        known = np.isfinite(both).all(axis=1)[order]
        wrong, dots = rule.broken[order], []
        for some, most in ((known & ~wrong, 300), (known & wrong, 200)):
            dots.append(both[order[some][:most]].tolist())
        made, total = rule.text.split(" = ")[::-1]
        return made, total, *dots

    def _sums(self, amounts: dict, order: np.ndarray) -> list:
        """The rules c = a + b and c = a * b."""
        rules = []
        if len(amounts) < 3:
            return rules
        off, some = {c: _tolerance(z) for c, z in amounts.items()}, order[:300]
        names = list(amounts)
        few = np.column_stack([amounts[c][some] for c in names])
        near = np.column_stack([off[c][some] for c in names])
        for i, j in combinations(range(len(names)), 2):
            a, b = names[i], names[j]
            for sign, does in (("+", np.add), ("*", np.multiply)):
                gap = np.abs(does(few[:, i], few[:, j])[:, None] - few)
                known = np.isfinite(gap).sum(axis=0)
                fits = (gap <= near).sum(axis=0)
                # Where few of these rows have all three values, only all rows can tell.
                likely = (fits >= 0.7 * known) & (known > 0)
                if likely.sum() > 2:  # besides themselves, such as when nearly all numbers are 0
                    likely &= ~self._fits_anyway(does, few[:, i], few[:, j], few, near)
                for k in np.flatnonzero(likely):
                    if k not in (i, j):
                        c = names[k]
                        rule = self._rule(c, a, b, sign, does, amounts, off[c], order)
                        rules += [rule] if rule else []
        return rules

    @staticmethod
    def _fits_anyway(does, x: np.ndarray, y: np.ndarray, few: np.ndarray, near) -> np.ndarray:
        """True for each column that these two make as well with other rows of one of them. So it is
        no rule, and this is clear from a few rows. ``_rule`` looks at all rows for the others."""
        out = np.zeros(few.shape[1], dtype=bool)
        for made in (does(np.roll(x, 1), y), does(x, np.roll(y, 1))):
            gap = np.abs(made[:, None] - few)
            known = np.isfinite(gap).sum(axis=0)
            out |= (known >= 200) & ((gap <= near).sum(axis=0) > 0.7 * known)
        return out

    def _rule(self, c, a, b, sign, does, amounts: dict, off, order) -> Optional[_Rule]:
        """The rule c = a + b or c = a * b, if nearly all rows follow it."""
        x, y, z = amounts[a], amounts[b], amounts[c]
        made = does(x, y)
        if self._fits(made, z, off) < 1 - self.MOST:
            return None
        # With other rows of one part it must not fit, or that one hardly matters.
        mixed = (x[order], y), (x, y[order])
        if any(self._fits(does(*parts), z, off) > 0.5 for parts in mixed):
            return None
        known = np.isfinite(made) & np.isfinite(z)
        wrong = known & (np.abs(made - z) > off)
        return _Rule(f"{c} = {a} {sign} {b}", [c, a, b], wrong, int(known.sum()), does)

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
            said = "These columns follow no rule that this check knows, so nothing was tested."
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
        return Shown(
            summary, [*self._drawn(found.dots), table], notes, rows="Rows that break a rule"
        )

    @staticmethod
    def _drawn(dots: Optional[tuple]) -> list:
        if dots is None:
            return []
        made, total, right, wrong = dots
        series = [
            {"role": "current", "name": "Breaks the rule", "points": wrong},
            {"role": "reference", "name": "Follows it", "points": right},
        ]
        note = "On the dashed line, the columns fit together. Shows some random rows."
        title = f"{total} against {made}"
        return [B.points(title, series, made, total, diagonal=True, note=note)]


def _tolerance(z: np.ndarray) -> np.ndarray:
    """How far each total can be from what its parts make, because all of them were rounded."""
    v = z[np.isfinite(z)][:1000]
    size = np.abs(v).max() or 1.0
    for digits in range(5):
        if np.allclose(v, np.round(v, digits), rtol=0, atol=1e-9 * size):
            return np.full(len(z), (1.01 if digits else 0.51) * 10.0**-digits)
    return 1e-6 * np.abs(z)

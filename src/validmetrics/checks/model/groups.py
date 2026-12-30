"""Does the model work equally well for the groups that you name?"""

from __future__ import annotations

from itertools import combinations
from typing import Callable, NamedTuple, Optional

import numpy as np
import pandas as pd

from ...calc.significance import fisher
from ...calc.values import near_one
from ...core import FAIL, WARN, Condition, Coverage, Measured, Shown, lt
from ...display import blocks as B
from ...errors import Unavailable
from ...wording import fmt_value, not_counted, small
from .base import ModelCheck
from .per_row import each_row, levels, named_column, why_not_judged, yardstick
from .scoring import rows_used


class _Group(NamedTuple):
    level: str  # of the second column, or empty when there is none
    name: str
    value: float
    margin: float  # the true value probably lies so far around it
    rows: int
    gap: float  # to the average, as a share. Above 0 is worse
    sure: bool  # whether chance does not explain the gap
    answered: float  # the share of its labelled rows that has a prediction


class _Apart(NamedTuple):
    least: str  # the group with the lower recall
    most: str
    gap: float


def _called(name: str, level: str) -> str:
    return f"{name} in {level}" if level else name


class GroupFairness(ModelCheck):
    """Compare the model across the groups of one column.

    Its limits are on how well each group is predicted. With two classes, that includes the recall
    of the positive one. How often each group gets it is measured too, as ``selection_gap``, and
    has no limit until you set one.

    ``control`` compares them within the levels of a second column. ``cost`` replaces the score.
    """

    name = "Performance by group"
    aka = "performance bias, fairness"
    weight = 7
    question = "Does the model work equally well for every group?"
    advice = (
        "Look at how many examples each group has and how they were labelled. If the gap remains, "
        "a separate threshold or more data for the group are the usual next steps."
    )
    requires = ("label", "predictions")
    labels = {
        "worst_gap": ("Largest confirmed gap to the average", "pct"),
        "selection_gap": ("Gap in how often the positive class is predicted", "pct"),
        "recall_gap": ("Gap in recall of the positive class", "pct"),
        "confirmed_recall_gap": ("Gap in recall of the positive class, beyond chance", "pct"),
        "groups": ("Groups compared", "int"),
    }
    FEW = 10  # rows of a class say nothing about its recall
    LARGE = 0.2  # so different can selection rates and recalls be without a word

    def __init__(
        self,
        column,
        control=None,
        max_groups: int = 10,
        min_rows: int = 30,
        cost: Optional[Callable] = None,
    ):
        super().__init__()
        self.column, self.control, self.cost = column, control, cost
        self.max_groups, self.min_rows = max_groups, min_rows

    @property
    def id(self):
        return f"GroupFairness.{self.column}"

    def default_conditions(self, found):
        limits = [Condition("worst_gap", lt(0.1), WARN), Condition("worst_gap", lt(0.2), FAIL)]
        yours = any(c.metric == "recall_gap" for c in self._custom)
        if found.metrics.get("confirmed_recall_gap") is not None and not yours:
            limits.append(Condition("confirmed_recall_gap", lt(self.LARGE), WARN))
        return limits + self._on_most_rows(found, limits)

    def measure(self, ctx):
        stick, values = yardstick(ctx, self.cost), each_row(ctx, self.cost)
        names, kept = self._levels(ctx, self.column), ctx.predictions.kept()
        within = np.full(len(names), "")
        if self.control is not None:
            within = self._levels(ctx, self.control).astype(str).to_numpy()
        groups, left_out, counted = self._groups(ctx, values, names, within, stick.is_share)
        if not groups:
            where = "" if self.control is None else f" at the same level of {self.control}"
            each = f"at least {self.min_rows} rows each that have a label and a prediction"
            raise Unavailable(f"Needs two groups{where} with {each}")
        worst = max([0.0, *(g.gap for g in groups if g.sure)])
        metrics = {"worst_gap": float(worst), "groups": len({g.name for g in groups})}
        rates, positive, apart = {}, None, None
        if ctx.task == "classification" and len(ctx.classes) == 2 and self.control is None:
            s, positive, named = ctx.predictions.scored(), ctx.classes[1], names[kept]
            rates = {g.name: self._rates(s, named == g.name, positive) for g in groups}
            metrics.update(self._spread(rates))
            hits = {g.name: self._hits(s, named == g.name, positive) for g in groups}
            apart = self._apart(hits)
            gap = None if metrics["recall_gap"] is None else apart.gap if apart else 0.0
            metrics["confirmed_recall_gap"] = gap
        metrics.update(rows_used(ctx, counted), compared_rows=sum(g.rows for g in groups))
        return Measured(
            metrics,
            coverage=Coverage("group", len(groups), left_out),
            no_value=dict.fromkeys(
                ("recall_gap", "confirmed_recall_gap"),
                f"fewer than two groups have {self.FEW} rows of that class",
            ),
            groups=groups,
            stick=stick,
            overall=float(values.mean()),
            rates=rates,
            positive=positive,
            apart=apart,
        )

    def _levels(self, ctx, column) -> pd.Series:
        """The group of every row, also of those that can't be scored: a group for which the model
        has no answers is one that nobody looked at."""
        return levels(*named_column(ctx, column), self.max_groups, by=ctx.has_label())

    def _groups(self, ctx, values, names: pd.Series, within: np.ndarray, as_share: bool) -> tuple:
        """(every group next to the others at its level, {one that can't be compared: why}, how many
        rows count for an average: those of a small group do as well)."""
        kept, labelled = ctx.predictions.kept(), ctx.has_label()
        groups, left_out, counted = [], {}, 0
        for level in pd.unique(within):
            here = within == level
            masks = {str(name): here & (names == name).to_numpy() for name in names.cat.categories}
            rows = {
                name: [int((mask & which).sum()) for which in (mask, labelled, kept)]
                for name, mask in masks.items()
            }
            why = {name: why_not_judged(self.min_rows, *n) for name, n in rows.items()}
            large = [name for name, n in rows.items() if n[-1] >= self.min_rows]
            if len(large) == 1:
                why[large[0]], large = "no other group to compare it with", []
            left_out.update({_called(name, level): said for name, said in why.items() if said})
            counted += int((here & kept).sum()) if large else 0
            for name in large:
                found = self._compare(values, masks[name][kept], here[kept], as_share)
                _, known, answered = rows[name]
                groups.append(_Group(level, name, *found, answered / known))
        return groups, left_out, counted

    @staticmethod
    def _compare(values, mask, here, as_share: bool) -> tuple:
        """One group against the others at the same level: ``value`` to ``sure`` of a ``_Group``."""
        (good,), power = near_one(values if as_share else -values)  # higher is better, always
        mine, rest, usual = good[mask], good[here & ~mask], good[here].mean()
        n, behind, sure = len(mine), usual - mine.mean(), False
        if len(rest) >= 2:
            noise = np.sqrt(mine.var(ddof=1) / n + rest.var(ddof=1) / len(rest))
            sure = rest.mean() - mine.mean() > 2.5 * noise
        gap = np.ldexp(behind, power) if as_share else behind / -usual if usual else 0.0
        around = np.ldexp(1.96 * mine.std(ddof=1) / np.sqrt(n), power)
        return float(values[mask].mean()), float(around), n, float(gap), sure

    def _rates(self, s, mask, pos) -> tuple:
        """How often the group is predicted positive, and its recall."""
        found, lost = self._hits(s, mask, pos)
        recall = found / (found + lost) if found + lost >= self.FEW else None
        return float((s.pred[mask.to_numpy()] == pos).mean()), recall

    @staticmethod
    def _hits(s, mask, pos) -> tuple:
        """How many rows of the positive class the model found in the group, and how many not."""
        right = s.pred[mask.to_numpy() & (s.y == pos)] == pos
        return int(right.sum()), int((~right).sum())

    def _apart(self, hits: dict) -> Optional[_Apart]:
        """The two groups with the largest gap in recall that chance does not explain."""
        recall = {name: a / (a + b) for name, (a, b) in hits.items() if a + b >= self.FEW}
        pairs = [sorted(pair, key=recall.get) for pair in combinations(recall, 2)]
        for least, most in sorted(pairs, key=lambda p: recall[p[0]] - recall[p[1]]):
            _, p = fisher(np.array([hits[least], hits[most]]))
            if p * len(pairs) < 0.01:  # the more pairs, the more often chance makes a gap
                return _Apart(least, most, recall[most] - recall[least])
        return None

    @staticmethod
    def _spread(rates: dict) -> dict:
        chosen = [r for r, _ in rates.values()]
        recall = [q for _, q in rates.values() if q is not None]
        return {
            "selection_gap": max(chosen) - min(chosen),
            "recall_gap": max(recall) - min(recall) if len(recall) > 1 else None,
        }

    def show(self, found):
        groups, stick, alone = found.groups, found.stick, self.control is None
        word, fmt, _ = stick
        cols = [("Group", "str"), (word, fmt), ("Rows", "int")]
        table = [[_called(g.name, g.level), g.value, g.rows] for g in groups]
        if found.rates:
            pos = found.positive
            cols += [(f"Predicted {pos}", "pct"), (f"Recall of {pos}", "pct")]
            table = [[*row, *found.rates[row[0]]] for row in table]
        if any(g.answered < 1 for g in groups):
            cols += [("Rows with a prediction", "pct")]
            table = [[*row, g.answered] for row, g in zip(table, groups)]
        lost = not_counted(found.metrics["missing_predictions"], "prediction")
        said = [*self._compared(found), self._recall(found), self._other_gap(found), lost]
        chart = self._bars(found) if alone else self._grid(found)
        gap, notes = found.metrics["worst_gap"], []
        if gap:  # one that chance does not explain
            notes.append((f"{word} differs between groups", gap >= 0.1))
        if found.apart and found.apart.gap >= self.LARGE:
            notes.append((f"Recall of {found.positive} differs between groups", True))
        notes = {str(self.column): notes} if notes else {}
        return Shown(said, [chart, B.table("Group sizes and rates", cols, table)], notes)

    def _compared(self, found) -> list:
        """Which group does worst, in sentences. With ``control``, groups are only compared at the
        same level. So all of them can be equal there, and still differ from level to level."""
        groups, (word, fmt, _) = found.groups, found.stick
        low = max(groups, key=lambda g: g.gap)
        if low.gap > 1e-9:
            here = "" if self.control is None else f"Where {self.control} is {low.level}, "
            said = f"{small(word) if here else word} is weakest for {low.name}"
            chance = "" if low.sure else "The gap is within what chance explains."
            return [f"{here}{said}, at {fmt_value(low.value, fmt)}.", chance]
        least, most = (at(groups, key=lambda g: g.value) for at in (min, max))
        if most.value - least.value <= 1e-9 * abs(most.value):
            return [f"{word} is the same for every group, {fmt_value(most.value, fmt)}."]
        ends = " and ".join(
            f"{fmt_value(g.value, fmt)} where {self.control} is {g.level}" for g in (least, most)
        )
        return [
            f"At each level of {self.control}, {small(word)} is the same for every group.",
            f"It differs between the levels: {ends}.",
        ]

    def _recall(self, found) -> str:
        """Groups with the same share of right answers can differ a lot in this: the model can find
        every positive row of one, and none of the other."""
        if (found.metrics.get("recall_gap") or 0) < self.LARGE:
            return ""
        recall = {name: rate for name, (_, rate) in found.rates.items() if rate is not None}
        least, most, chance = min(recall, key=recall.get), max(recall, key=recall.get), ""
        if found.apart and found.apart.gap >= self.LARGE:
            least, most, _ = found.apart
        else:
            chance = ", which chance can explain"
        return (
            f"Recall of {found.positive} is {fmt_value(recall[most], 'pct')} for {most} and "
            f"{fmt_value(recall[least], 'pct')} for {least}{chance}."
        )

    def _other_gap(self, found) -> str:
        """How often each group gets the positive class can differ a lot when all are predicted
        equally well. Whether that is a problem depends on the use, so there is no limit on it."""
        if found.metrics.get("selection_gap", 0) < self.LARGE:
            return ""
        chosen = {name: rate for name, (rate, _) in found.rates.items()}
        most, least = max(chosen, key=chosen.get), min(chosen, key=chosen.get)
        text = (
            f"{found.positive} is predicted for {fmt_value(chosen[most], 'pct')} of {most} and "
            f"{fmt_value(chosen[least], 'pct')} of {least}."
        )
        if any(c.metric == "selection_gap" for c in self._custom):
            return text
        return f"{text} To judge that too, set a limit on selection_gap."

    @staticmethod
    def _bars(found) -> dict:
        items, (word, fmt, as_share) = [], found.stick
        for g in found.groups:
            low, high = max(0.0, g.value - g.margin), g.value + g.margin
            high = min(1.0, high) if as_share else high
            flag = g.sure and g.gap >= 0.1
            items.append(B.item(g.name, g.value, low=low, high=high, flag=flag))
        note = "Thin lines show the range that the true value probably lies in."
        return B.bars(f"{word} by group", items, fmt, found.overall, "overall", note=note)

    def _grid(self, found) -> dict:
        word, fmt, as_share = found.stick
        cells = {(g.level, g.name): g.value for g in found.groups}
        rows, names = (list(dict.fromkeys(k)) for k in zip(*cells))
        return B.matrix(
            f"{word} by group",
            rows,
            names,
            [[cells.get((level, name)) for name in names] for level in rows],
            "seq",
            fmt,
            str(self.control),
            str(self.column),
            top=1.0 if as_share else max(abs(v) for v in cells.values()) or 1.0,
        )

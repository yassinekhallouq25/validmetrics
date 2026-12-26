"""Values outside a range: that of their own column, or that of a reference."""

from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np

from ...display import blocks as B
from ...wording import fmt_value, says


class Outside(NamedTuple):
    """The values of one column that lie outside a range, as a row of a table."""

    column: str
    share: float
    values: int
    far: int  # how many of them are absurd
    low: float  # the range
    high: float
    lowest: float  # seen
    highest: float
    write: Callable = fmt_value  # how to write a value

    @classmethod
    def of(cls, column, v: np.ndarray, hit, far, low, high, write=None) -> Outside:
        """``hit`` and ``far`` are True for some of the numbers in ``v``."""
        here, n = v[np.isfinite(v)], int(hit.sum())
        seen = float(here.min()), float(here.max())
        about = str(column), n / len(here), n, int(far.sum())
        return cls(*about, float(low), float(high), *seen, write or fmt_value)

    @property
    def row(self) -> list:
        """The numbers stay numbers, so that the page can round them."""
        ends = self[4:8]
        return [*self[:4], *(ends if self.write is fmt_value else map(self.write, ends))]

    @property
    def excess(self) -> float:
        """How far the furthest value lies outside, in widths of the range."""
        return max(self.highest - self.high, self.low - self.lowest) / ((self.high - self.low) or 1)

    @property
    def furthest(self) -> str:
        above = self.highest - self.high > self.low - self.lowest
        return self.write(self.highest if above else self.lowest)


def far_values(found: list, where: str) -> str:
    """'3 values lie far beyond the rest, such as 999 in age.'"""
    n, worst = sum(r.far for r in found), max((r for r in found if r.far), key=lambda r: r.excess)
    such = ":" if n == 1 else ", such as"
    return f"{says(n, 'value', 'lie')} far {where}{such} {worst.furthest} in {worst.column}."


def outside_charts(title: str, found: list, word: str, most: float) -> list:
    """word: what the range is, usual or known. most: from this share on, a bar stands out."""
    cols = [
        ("Column", "feature"),
        ("Share", "pct"),
        ("Values", "int"),
        ("Far out", "int"),
        (f"{word} from", "num"),
        (f"{word} to", "num"),
        ("Lowest seen", "num"),
        ("Highest seen", "num"),
    ]
    items = [B.item(r.column, r.share, flag=r.share >= most) for r in found[:20]]
    rows = [r.row for r in sorted(found, key=lambda r: -r.far)]
    return [
        B.bars(title, items, "pct", features=True),
        B.table(f"{word} range and what was seen", cols, rows),
    ]

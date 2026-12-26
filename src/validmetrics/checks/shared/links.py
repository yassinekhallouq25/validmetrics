"""How columns are linked, with each other and with the label."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from ...calc.kinds import NUM
from ...calc.relations import column_power
from ...wording import listed


def how_measured(kinds: Sequence) -> str:
    """What ``associations`` uses for columns of these kinds, in a sentence."""
    nums = sum(k == NUM for k in kinds)
    cats = len(kinds) - nums
    used = [
        ("Spearman's rank correlation", "two numbers", nums > 1),
        ("Cramér's V", "two categories", cats > 1),
        ("the correlation ratio", "one of each", nums and cats),
    ]
    said = [f"{how} for {what}" for how, what, there in used if there]
    if len(said) == 1:
        return f"Measured with {said[0].split(' for ')[0]}."
    return f"Measured with {''.join(listed(said))}."


def with_label(ctx, which: str, table: pd.DataFrame, most: int = 5000) -> tuple:
    """(the table, the label) for the rows of one side that have one, and at most so many.

    table: columns with one value for each row of that side, such as its features
    """
    ds, here = ctx.side(which), ctx.has_label(which)
    # The same length and seed on both, so the same rows.
    return ctx.sample(table[here], most), ctx.sample(ds.df[ds.label][here], most)


def single_power(ctx, table: pd.DataFrame, kinds: dict) -> tuple:
    """How well each column of a table predicts the label of the current data alone: (power,
    standard error)."""
    return column_power(*with_label(ctx, "current", table), kinds, ctx.task, ctx.seed)

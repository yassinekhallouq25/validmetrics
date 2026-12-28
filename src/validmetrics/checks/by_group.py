"""Another check, repeated for every value of a column."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..calc.values import as_str
from ..core import (
    FAIL,
    INFO,
    NOT_APPLICABLE,
    PASS,
    SKIP,
    WARN,
    Check,
    Condition,
    Coverage,
    Measured,
    Shown,
    eq,
    lt,
)
from ..core.check import as_check
from ..core.status import ONE
from ..data import Context, Dataset
from ..display import blocks as B
from ..display.examples import Rows
from ..errors import NotApplicable, lacking
from ..wording import not_counted, plural, small


class GroupBy(Check):
    """Run another check separately for every value of a column."""

    def __init__(self, check: Check, column, max_groups: int = 12, min_rows: int = 50):
        super().__init__()
        self.check, self.column = as_check(check), column
        self.max_groups, self.min_rows = max_groups, min_rows
        self.name, self.group = f"{check.name} by {column}", check.group
        self.question, self.advice, self.weight = check.question, check.advice, check.weight
        self.finds_rows, self.compares = check.finds_rows, check.compares
        self.labels = {
            **check.labels,
            "failed_share": ("Share of groups with a problem", "pct"),
            "failed_groups": ("Groups with a problem", "int"),
            "rows_checked": ("Share of rows in a group that was checked", "pct"),
        }

    @property
    def id(self):
        return f"{self.check.id}.by.{self.column}"

    def default_conditions(self, found):
        return [Condition("failed_groups", eq(0), WARN), Condition("failed_share", lt(0.5), FAIL)]

    def measure(self, ctx):
        for side, ds in ctx.sides.items():
            if self.column not in ds.df.columns:
                where = "the reference" if side == "reference" else "the current data"
                raise lacking("column", f"{where} has no column {self.column!r}")
        group_of = {side: self._groups(ds) for side, ds in ctx.sides.items()}
        names, left_out = self._choose(group_of)
        results, behind = {}, np.zeros(len(ctx.current), dtype=bool)
        for name in names:
            here = {side: (groups == name).to_numpy() for side, groups in group_of.items()}
            res = self.check.evaluate(self._part(ctx, here))
            if res.status == NOT_APPLICABLE:
                raise NotApplicable(res.summary)
            if res.status == SKIP:
                left_out[name] = small(res.summary)
                continue
            results[name] = res
            if res.rows is not None:
                behind[np.flatnonzero(here["current"])[res.rows.to_numpy()]] = True
        judged = {name: res.status for name, res in results.items() if res.status != INFO}
        if judged:
            others = (name for name in results if name not in judged)
            left_out.update(dict.fromkeys(others, "nothing to judge it by"))
        bad, seen = sum(status != PASS for status in judged.values()), judged or results
        coverage = Coverage("group", len(seen), left_out)
        why = "there is nothing to judge a group by"
        return Measured(
            {
                "failed_groups": bad if judged else None,
                "failed_share": bad / len(judged) if judged else None,
                "rows_checked": float(group_of["current"].isin(list(seen)).mean()),
                **self._numbers(results),
            },
            Rows(behind, limit=0) if behind.any() else None,  # each group shows its own
            coverage,
            {"failed_groups": why, "failed_share": why},
            results=results,
            judged=list(judged),
            no_group=int(group_of["current"].isna().sum()),
        )

    def _groups(self, ds: Dataset) -> pd.Series:
        """The group of every row by position, with a gap where there is none."""
        s = ds.df[self.column].reset_index(drop=True)
        return pd.Series(as_str(s.astype(object)), dtype=object).where(s.notna())

    def _choose(self, group_of: dict) -> tuple:
        """(the groups to check, {any other: why not})."""
        sizes, new, gone = group_of["current"].value_counts(), [], []
        names, few = list(sizes.index[sizes >= self.min_rows]), sizes.index[sizes < self.min_rows]
        if "reference" in group_of:
            known = group_of["reference"].value_counts()
            gone = [name for name in known.index[known >= self.min_rows] if name not in sizes]
            if {"reference", "reference_label"} & {*self.check.requires}:
                new = [name for name in names if name not in known]
                names = [name for name in names if name in known]
        most = "largest is" if self.max_groups == 1 else f"{self.max_groups} largest are"
        return names[: self.max_groups], {
            **dict.fromkeys(names[self.max_groups :], f"only the {most}"),
            **dict.fromkeys(new, "no rows in the reference"),
            **dict.fromkeys(gone, "no rows in the current data"),
            **dict.fromkeys(few, f"fewer than {self.min_rows} rows"),
        }

    @staticmethod
    def _part(ctx: Context, here: dict) -> Context:
        """The same inputs with only these rows."""
        now, old = (
            ctx.sides[side].rows(here[side]) if side in here and here[side].any() else None
            for side in ("current", "reference")
        )
        return ctx.with_data(now, old)

    @staticmethod
    def _numbers(results: dict) -> dict:
        """The metrics of each group. Those of a single class or feature stay behind."""
        return {
            f"{metric}.{name}": value
            for name, res in results.items()
            for metric, value in res.metrics.items()
            if "." not in metric and not metric.startswith("reference_")
        }

    def show(self, found):
        bad, results, judged = found.metrics["failed_groups"], found.results, found.judged
        if not judged:
            summary = f"{plural(len(results), 'group')}, and nothing to judge them by."
        elif bad:
            have = "has" if bad == 1 else "have"
            summary = f"{bad} of {plural(len(judged), 'group')} {have} a problem."
        elif len(judged) == 1:
            summary = f"{judged[0]} is fine."
        else:
            summary = f"All {len(judged)} groups are fine."
        cols = [(str(self.column), "str"), ("Result", "str"), ("Finding", "str")]
        rows = [[name, ONE[res.status], res.summary] for name, res in results.items()]
        views = [
            {"name": name, "blocks": [B.text(res.summary), *res.blocks]}
            for name, res in results.items()
        ]
        return Shown(
            [summary, not_counted(found.no_group, str(self.column))],
            [B.table("Result by group", cols, rows), B.tabs("Look inside a group", views)],
        )

"""Row-level validity: your own rules."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ..core import FAIL, WARN, Check, Condition, Coverage, Measured, Shown, gte
from ..display import blocks as B
from ..display.examples import Rows
from ..rules import judge, listed
from ..wording import fmt_value, plural


class RowRules(Check):
    """Check every row against rules: ``RowRules({"age": [rules.in_range(0, 120)]})``."""

    name = "Row rules"
    group = "Rules"
    weight = 8
    question = "Does every row follow the rules you set?"
    advice = (
        "Correct these rows at the source, or leave them out. validmetrics.rules.apply(df, rules) "
        "tells for every row which rules it follows."
    )
    finds_rows = True
    compares = False
    labels = {
        "pass_share": ("Rows that follow every rule", "pct"),
        "worst_rule_share": ("Rows that follow the weakest rule", "pct"),
        "pass": ("Rows that follow", "pct"),
        "judged": ("Values judged by", "pct"),
    }

    def __init__(self, rules: dict, name: Optional[str] = None):
        super().__init__()
        self.rules = listed(rules)
        if name:
            self.name = name

    @property
    def id(self):
        return "RowRules" if self.name == "Row rules" else f"RowRules.{self.name}"

    def default_conditions(self, found):
        return [
            Condition("pass_share", gte(1), WARN),
            Condition("pass_share", gte(0.95), FAIL),
        ]

    def measure(self, ctx):
        got = judge(ctx.current.given, self.rules)  # one column per rule
        judged, follow = got.notna(), got.fillna(True).to_numpy(dtype=bool)
        share = {name: float(got[name].mean()) for name in got if judged[name].any()}
        left_out = {name: "no values" for name in got if name not in share}
        coverage = Coverage("rule", len(share), left_out)
        rules_of: dict = {}  # {column: the places of its rules}
        for k, rule in enumerate(self.rules):
            rules_of.setdefault(rule.column, []).append(k)
        metrics = {
            "pass_share": float(follow.all(axis=1).mean()),
            "worst_rule_share": min(share.values()),
            **{f"pass.{name}": share.get(name) for name in got},
            **{f"judged.{name}": float(judged[name].mean()) for name in got},
        }
        return Measured(
            metrics,
            None if follow.all() else self._broken(got.columns, ~follow, rules_of),
            coverage,
            {f"pass.{name}": "its column has no values" for name in left_out},
            share=share,
            # A gap counts when none of the rules for its column looks at gaps.
            gaps=sum(int((~judged.iloc[:, at]).all(axis=1).sum()) for at in rules_of.values()),
        )

    @staticmethod
    def _broken(names: pd.Index, broken: np.ndarray, rules_of: dict) -> Rows:
        """The rows that break a rule, with the names of the first ones they break."""
        return Rows.with_cells(
            len(broken),
            {column: broken[:, at].any(axis=1) for column, at in rules_of.items()},
            beside={"Broken rule": lambda at: ["; ".join(names[row][:3]) for row in broken[at]]},
            limit=10,
        )

    def show(self, found):
        items, notes, share = [], {}, found.share
        for rule in sorted((r for r in self.rules if r.name in share), key=lambda r: share[r.name]):
            v = share[rule.name]
            items.append(B.item(rule.name, v, flag=v < 0.95))
            if v < 1:
                text = f"{fmt_value(1 - v, 'pct')} of values break a rule: {rule.name}"
                notes.setdefault(str(rule.column), []).append((text, v < 0.95))
        summary = "Every row follows every rule."
        if found.rows is not None:
            summary = f"{fmt_value(found.metrics['pass_share'], 'pct')} of rows follow every rule."
        elif found.gaps:
            summary = "No value breaks a rule."
        gaps = f"{plural(found.gaps, 'missing value')} {'was' if found.gaps == 1 else 'were'}"
        note = "Missing values are only judged by not_null."
        return Shown(
            [summary, f"{gaps} not judged." if found.gaps else ""],
            [B.bars("Rows that follow each rule", items, "pct", note=note)],
            notes,
            rows="Rows that break a rule",
        )

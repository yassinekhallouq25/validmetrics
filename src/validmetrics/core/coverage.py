"""What a check had to leave out.

A pass has to mean that something was checked. So a check that goes through features, groups or
rules says how many of them it checked, and why not the others. The result tells the reader, and a
check that has nothing left to check is skipped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from ..display import blocks as B
from ..errors import Unavailable
from ..wording import some

MOST = 3  # names in a sentence


@dataclass(frozen=True)
class Coverage:
    """There is none of nothing: with ``seen`` at 0, this raises ``Unavailable`` with the reasons.

    what:     what the check goes through, such as 'feature', 'group' or 'rule'
    seen:     how many of them it checked
    left_out: {name: why not}, such as {"age": "no values in the reference"}
    every:    how many there are in all, when that is not ``seen`` and ``left_out`` together
    """

    what: str
    seen: int
    left_out: Dict[Any, str] = field(default_factory=dict)
    every: Optional[int] = None

    def __post_init__(self):
        if self.seen:
            return
        if not self.left_out:
            raise Unavailable(f"Needs a {self.what}")
        raise Unavailable(f"No {self.what} to check: {self._reasons()}")

    @property
    def share(self) -> float:
        """How many of them it checked, from 0 to 1. A limit on ``coverage`` tests this."""
        return self.seen / (self.every or self.seen + len(self.left_out))

    @property
    def said(self) -> str:
        """A sentence for the summary, empty when nothing was left out."""
        return f"Not checked: {self._reasons()}." if self.left_out else ""

    def blocks(self, say: Callable = str) -> list:
        """A table with all that was left out, when the sentence has no room for it. ``say`` is
        applied to the reasons, to call the datasets by their names."""
        if max(map(len, self._by_reason().values()), default=0) <= MOST:
            return []
        rows = [[str(name), say(why)] for name, why in self.left_out.items()]
        kind = "feature" if self.what == "feature" else "str"
        columns = [(self.what.capitalize(), kind), ("Why", "str")]
        return [B.table("Not checked", columns, rows, limit=200)]

    def _by_reason(self) -> dict:
        out: dict = {}
        for name, why in self.left_out.items():
            out.setdefault(why, []).append(str(name))
        return out

    def _reasons(self) -> str:
        """'age and plan (no values in the reference), note (too few rows to tell)'"""
        return ", ".join(f"{some(names, MOST)} ({why})" for why, names in self._by_reason().items())

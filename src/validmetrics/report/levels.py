"""Where the metrics of a stored check are, next to the limits that they can fail by."""

from __future__ import annotations

import math
from typing import List, NamedTuple, Optional

from ..core import FAIL
from ..wording import fmt_value


class Level(NamedTuple):
    """Where one metric is, next to the limit that it would fail by."""

    metric: str
    label: str
    fmt: str
    value: float
    limit: float
    low: bool  # whether lower is worse
    reference: Optional[float]
    noise: float  # its standard error, or 0

    @property
    def loss(self) -> float:
        """The value, turned around if needed: higher is worse."""
        return -self.value if self.low else self.value

    def __str__(self) -> str:
        return fmt_value(self.value, self.fmt)


def levels_of(check: dict) -> List[list]:
    """What a stored check says about each metric that can fail by one end, as plain lists that
    ``Level`` takes. A history that keeps only a little of each run keeps these."""
    if "levels" in check:
        return check["levels"]
    metrics, found = check.get("metrics") or {}, {}
    for c in check.get("conditions") or []:
        ends = [end for end in (c.get("low"), c.get("high")) if _is_number(end)]
        usual = c.get("softened") or c.get("severity") == FAIL
        if not usual or len(ends) != 1 or not _is_number(c.get("value")):
            continue
        name = c["metric"]
        reference, noise = metrics.get(f"reference_{name}"), metrics.get(f"noise.{name}")
        found[name] = [
            name,
            c.get("label", name),
            c.get("fmt", "num"),
            c["value"],
            ends[0],
            _is_number(c.get("low")),
            reference if _is_number(reference) else None,
            noise if _is_number(noise) else 0.0,
        ]
    return [*found.values()]


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

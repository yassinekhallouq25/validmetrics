"""Does a check that only warns, because of a guess, get worse from batch to batch?

A model that knows the reference by heart looks worse in every batch, by about as much each time.
So that explains a score that is always low, and none that keeps falling.
"""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from ..report.levels import Level
from ..wording import fmt_value

FIRST = 3  # batches that tell how it is from the start
LEAST = 0.15  # a smaller change, as a share, is no decline
ERRORS = 3.5  # standard errors, as for a score that fails


class FromTheStart:
    """The levels of one check in its first batches without an alert."""

    def __init__(self):
        self._known: dict = {}

    def learn(self, levels: List[list]):
        for level in map(Level._make, levels):
            if not self._of(level):  # none yet, or next to another reference
                self._known[level.metric] = []
            if len(self._known[level.metric]) < FIRST:
                self._known[level.metric].append(level)

    def decline(self, levels: List[list]) -> Optional[str]:
        """A sentence when one of them is worse than at the start, and empty when none is. None when
        nothing is known about the start."""
        unknown = not levels
        for level in map(Level._make, levels):
            before = self._of(level)
            if not before:
                unknown = True
            elif _is_worse(level, before):
                usual = _median(before)
                return (
                    f"It got worse since the first batches, and that is no guess: {level.label} "
                    f"was {fmt_value(usual, level.fmt)}, and is {level} now."
                )
        return None if unknown else ""

    def _of(self, level: Level) -> List[Level]:
        return [
            old
            for old in self._known.get(level.metric, [])
            if old.reference == level.reference and old.low == level.low
        ]


def _is_worse(now: Level, before: List[Level]) -> bool:
    """Whether it is so much worse than in these batches that it would fail next to them."""
    reference, usual = now.reference, _median(before)
    if reference is not None:  # nobody has to be better than that
        usual = min(usual, reference) if now.low else max(usual, reference)
    room = abs(now.limit)
    if reference is not None:
        room = abs(now.limit - reference) * (abs(usual / reference) if reference else 1)
    noise = math.hypot(now.noise, float(np.median([level.noise for level in before])))
    room = max(room, LEAST * abs(usual), ERRORS * noise)
    return now.loss - (-usual if now.low else usual) > room


def _median(levels: List[Level]) -> float:
    return float(np.median([level.value for level in levels]))

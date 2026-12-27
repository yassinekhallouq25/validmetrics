"""How much a normal batch differs from the data around it.

One week of weather never looks like four months of it, and neither do the sales of one week. So
nearly every week would count as drift, although nothing is wrong. The training data know better:
each of their weeks was normal. Checking every one of them against all others shows how far the
numbers go by themselves, and a limit that comes before that gives way.
"""

from __future__ import annotations

import math
import warnings
from typing import List

import numpy as np
import pandas as pd

from ..calc.dates import length_of_time, timestamps
from ..checks.batch import BatchCheck
from ..core import INFO, SKIP, WARN
from ..data import Context
from ..suites import monitoring_suite

FEWEST = 4  # batches in the reference, to say what is usual
MOST = 26  # to look at, spread over all of them
ROWS = 30  # in a batch. Smaller ones say too little
SAMPLE = 10_000  # rows of the reference, which is enough to see how much it moves


def usual_moves(reference, every) -> dict:
    """{check: {metric: (low, high)}} over the batches of a reference. Empty when it has too few."""
    ds = reference.dataset
    if len(ds) > SAMPLE:
        ds = ds.with_df(ds.df.sample(SAMPLE, random_state=0).sort_index())
    parts = _batches(ds, every)
    if len(parts) < FEWEST:
        return {}
    found: dict = {}
    checks = [c for c in monitoring_suite().checks if not isinstance(c, BatchCheck)]
    settings = (0, reference.positive, reference.threshold, False)
    for mask in parts[:: -(-len(parts) // MOST)]:
        sides = ds.with_df(ds.df[mask]), ds.with_df(ds.df[~mask])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # these were said about the whole
            context = Context(*sides, None, *settings)
            for check in list(checks):
                result = check.evaluate(context)
                if result.status in (SKIP, INFO):
                    continue
                if all(c.severity == WARN for c in result.conditions):
                    checks.remove(check)  # it never makes an alert, so this can save the time
                    continue
                for metric in _judged(result):
                    value = result.metrics[metric]
                    if isinstance(value, (int, float)) and np.isfinite(value):
                        found.setdefault(check.id, {}).setdefault(metric, []).append(float(value))
    return {k: {m: _ends(v) for m, v in of.items()} for k, of in found.items()}


def _judged(result) -> set:
    """The numbers with a limit. For drift, that is one for each feature. Then the number of
    features that drifted needs no room of its own, or a real change could hide in it."""
    features = {m for m in result.metrics if m.startswith("strength.")}
    return features or {c.metric for c in result.conditions}


def _ends(values: List[float]) -> tuple:
    """The lowest and the highest, rounded outwards, so that no decimal decides."""
    return _rounded(min(values), math.floor), _rounded(max(values), math.ceil)


def _rounded(v: float, way) -> float:
    """To two digits: 0.9998 becomes 1, and 0.596 becomes 0.59 downwards."""
    if not v:
        return 0.0
    step = 10.0 ** (math.floor(math.log10(abs(v))) - 1)
    return float(f"{way(v / step - 1e-9 if way is math.ceil else v / step + 1e-9) * step:.6g}")


def spans_enough(ds, every) -> bool:
    """Whether a dataset has enough batches to say what is usual."""
    return len(_batches(ds, every)) >= FEWEST


def _batches(ds, every) -> List[np.ndarray]:
    """Which rows belong to each batch, the latest first."""
    if ds.datetime is None:
        return []
    when = timestamps(ds.df[ds.datetime])
    ago = ((when.max() - when) / length_of_time(every)).to_numpy()
    number = np.where(np.isfinite(ago), np.floor(ago), -1)
    counts = pd.Series(number[number >= 0]).value_counts()
    return [number == n for n in sorted(counts.index[counts >= ROWS])]

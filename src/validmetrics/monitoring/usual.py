"""How much a normal batch differs from the data around it.

One week of weather never looks like four months of it, and neither do the sales of one week. So
nearly every week would count as drift, although nothing is wrong. The training data know better:
each of their weeks was normal. Checking every one of them against all others shows how far the
numbers go by themselves, and a limit that comes before that gives way.
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
import warnings
from typing import List, Union

import numpy as np
import pandas as pd

from ..calc.dates import length_of_time, timestamps
from ..checks.batch import BatchCheck
from ..checks.model.base import counts_rows
from ..core import INFO, PASS, SKIP, WARN, Check
from ..data import Context

_OF_EVERY_CHECK = {*dir(Check), *vars(Check())}
FEWEST = 4  # batches in the reference, to say what is usual
MOST = 26  # to look at, spread over all of them
ROWS = 30  # in a batch. Smaller ones say too little
SAMPLE = 10_000  # rows of the reference, which is enough to see how much it moves


def moving(checks: List[Check]) -> dict:
    """{key: check} for those that compare a batch with the reference."""
    return {c.key: c for c in checks if not isinstance(c, BatchCheck)}


def settings_of(check: Check) -> dict:
    """What makes two checks of one kind measure something else. Names and limits don't."""
    own = {k: _written(v) for k, v in vars(check).items() if k not in _OF_EVERY_CHECK}
    return {**own, "features": _written((check._only, check._ignored))}


def _written(setting) -> Union[str, dict]:
    """The same text in every session. By itself, Python tells where an object is in memory."""
    if isinstance(setting, Check):  # such as the one that is repeated for each group
        return {"check": setting.id, **settings_of(setting)}
    text = re.sub(r" at 0x[0-9a-fA-F]+", "", repr(getattr(setting, "__qualname__", setting)))
    parts = setting.values() if isinstance(setting, dict) else [setting]
    if any(hasattr(part, "predict") for part in parts):
        # A model can write out its settings, such as a password, and this goes into a file.
        return f"models {hashlib.sha256(text.encode('utf-8', 'replace')).hexdigest()[:16]}"
    return text


def usual_moves(reference, every, checks: List[Check]) -> dict:
    """{check: {metric: (low, high)}} over the batches of a reference. Empty when it has too few."""
    ds = reference.dataset
    if len(ds) > SAMPLE:
        ds = ds.with_df(ds.df.sample(SAMPLE, random_state=0).sort_index())
    parts = _batches(ds, every)
    if len(parts) < FEWEST:
        return {}
    found: dict = {}
    todo = {key: copy.copy(c) for key, c in moving(checks).items()}
    for check in todo.values():
        check.usual = {}
    settings = (0, reference.positive, reference.threshold, False)
    for mask in parts[:: -(-len(parts) // MOST)]:
        sides = ds.rows(mask), ds.rows(~mask)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # these were said about the whole
            context = Context(*sides, None, *settings)
            for key, check in list(todo.items()):
                result = check.evaluate(context)
                if result.status in (SKIP, INFO) or not _rests_on_enough(result):
                    continue
                if all(c.severity == WARN for c in result.conditions):
                    del todo[key]  # it never makes an alert, so this can save the time
                    continue
                for metric in _judged(result):
                    value = result.metrics[metric]
                    if isinstance(value, (int, float)) and np.isfinite(value):
                        found.setdefault(key, {}).setdefault(metric, []).append(float(value))
    return {k: {m: _ends(v) for m, v in of.items()} for k, of in found.items()}


def _rests_on_enough(result) -> bool:
    """Whether the scores of a batch speak for it. A few rows can have any score, and that would
    move the limit to where nothing breaks it any more."""
    here = (c for c in result.conditions if not c.metric.startswith("reference_"))
    few = result.metrics.get("evaluated_rows", ROWS) < ROWS
    return not few and all(c.status == PASS for c in here if counts_rows(c.metric))


def _judged(result) -> set:
    """The numbers with a limit. For drift, that is one for each feature. Then the number of
    features that drifted needs no room of its own, or a real change could hide in it. How many rows
    are behind a score gets none either: a few don't speak for all, however usual that is."""
    features = {m for m in result.metrics if m.startswith("strength.")}
    return features or {c.metric for c in result.conditions if not counts_rows(c.metric)}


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

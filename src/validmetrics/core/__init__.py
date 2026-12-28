"""What a check, a limit and a result are.

A check works in three steps. It **measures**, and only this step sees your data and your model. Its
limits **judge** the numbers. Then it **shows** them, in words, charts and code to copy.
"""

from .check import Check
from .coverage import Coverage
from .function import check
from .limits import (
    WEAK,
    Condition,
    ConditionResult,
    Op,
    between,
    eq,
    finite_or_none,
    gt,
    gte,
    lt,
    lte,
    near_reference,
    no_more_than_chance,
    no_worse_than_reference,
)
from .results import CheckResult, Measured, Outcome, Shown
from .status import ERROR, FAIL, INFO, NOT_APPLICABLE, PASS, SKIP, WARN

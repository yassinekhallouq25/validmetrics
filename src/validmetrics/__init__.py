"""validmetrics: validate ML data and models, then keep watching them.

import validmetrics as vm

train = vm.Dataset(train_df, label="target")
test = vm.Dataset(test_df, label="target")
report = vm.full_suite().run(test, train, model=model)
report.save_html("report.html")
"""

from . import rules
from .checks import *  # noqa: F403
from .checks import __all__ as _checks
from .core import (
    Check,
    CheckResult,
    Condition,
    Coverage,
    Measured,
    Outcome,
    Shown,
    between,
    check,
    eq,
    gt,
    gte,
    lt,
    lte,
    near_reference,
    no_more_than_chance,
    no_worse_than_reference,
)
from .data import Context, Dataset
from .display import blocks
from .errors import Unavailable
from .monitoring import Dashboard, Monitor, Reference
from .report import History, Report, ValidationFailed
from .suites import (
    Suite,
    drift_suite,
    full_suite,
    integrity_suite,
    monitoring_suite,
    performance_suite,
    release_suite,
    split_suite,
)
from .version import __version__

__all__ = [
    *_checks,
    "blocks",
    "rules",
    "Check",
    "CheckResult",
    "Condition",
    "Context",
    "Coverage",
    "Dashboard",
    "Dataset",
    "History",
    "Measured",
    "Monitor",
    "Outcome",
    "Reference",
    "Report",
    "Shown",
    "Suite",
    "Unavailable",
    "ValidationFailed",
    "between",
    "check",
    "eq",
    "gt",
    "gte",
    "lt",
    "lte",
    "near_reference",
    "no_more_than_chance",
    "no_worse_than_reference",
    "drift_suite",
    "full_suite",
    "integrity_suite",
    "monitoring_suite",
    "performance_suite",
    "release_suite",
    "split_suite",
]

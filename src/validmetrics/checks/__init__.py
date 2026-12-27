"""All checks, by family.

A folder or file here is a family, the same as in a report. To add a check, write the class in the
file of its subject, add it to the list of its family, and describe it in docs/CHECKS.md.
"""

from . import batch, drift, model, quality, split
from .batch import *  # noqa: F403
from .by_group import GroupBy
from .drift import *  # noqa: F403
from .model import *  # noqa: F403
from .quality import *  # noqa: F403
from .rules import RowRules
from .split import *  # noqa: F403

# What the suites are built from.
INTEGRITY, SPLIT = quality.CHECKS, split.CHECKS
DRIFT, PERFORMANCE = drift.CHECKS, model.CHECKS
BATCH = batch.CHECKS  # for data that keeps coming
# These need settings, so no suite includes them.
CONFIGURED = [RowRules, *model.CONFIGURED, GroupBy]

__all__ = [c.__name__ for c in INTEGRITY + SPLIT + DRIFT + PERFORMANCE + BATCH + CONFIGURED]

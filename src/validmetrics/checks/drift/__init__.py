"""Drift: has the data moved since the reference?"""

from .categories import NewCategories, NewLabels
from .distributions import FeatureDrift, LabelDrift, PredictionDrift, StatisticsChange
from .gaps import NewMissingValues
from .links import CorrelationChange, PowerChange
from .multivariate import MultivariateDrift
from .ranges import OutOfRange
from .schema import SchemaMatch
from .spikes import ValueSpikes

# In the order in which a suite runs them.
CHECKS = [
    SchemaMatch,
    FeatureDrift,
    MultivariateDrift,
    NewMissingValues,
    CorrelationChange,
    NewCategories,
    OutOfRange,
    ValueSpikes,
    LabelDrift,
    NewLabels,
    PowerChange,
    PredictionDrift,
    StatisticsChange,
]

__all__ = [c.__name__ for c in CHECKS]

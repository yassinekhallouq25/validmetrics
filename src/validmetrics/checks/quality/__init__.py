"""Data quality: is one table sound, on its own?"""

from .columns import ColumnProfile, ConstantColumns
from .dates import DateGaps, FutureDates
from .extremes import Outliers
from .fitting import BrokenRules
from .gaps import FilledGaps, HiddenMissing, MissingValues
from .labels import ClassBalance, ConflictingLabels, UnlabelledSegments
from .leaks import IdentifierLeakage, LabelLeakage
from .links import CorrelatedFeatures, DuplicateColumns
from .rows import DuplicateRows, RepeatedIds, UnusualRows
from .strings import BrokenText, JunkText, MixedTypes, SpellingVariants, StringLengths

# In the order in which a suite runs them.
CHECKS = [
    ColumnProfile,
    MissingValues,
    HiddenMissing,
    FilledGaps,
    DuplicateRows,
    RepeatedIds,
    DuplicateColumns,
    ConflictingLabels,
    ConstantColumns,
    MixedTypes,
    SpellingVariants,
    JunkText,
    BrokenText,
    StringLengths,
    Outliers,
    UnusualRows,
    BrokenRules,
    DateGaps,
    FutureDates,
    ClassBalance,
    UnlabelledSegments,
    CorrelatedFeatures,
    LabelLeakage,
    IdentifierLeakage,
]

__all__ = [c.__name__ for c in CHECKS]

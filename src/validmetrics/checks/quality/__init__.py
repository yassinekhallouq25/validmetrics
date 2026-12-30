"""Data quality: is one table sound, on its own?"""

from .columns import ColumnProfile, ConstantColumns
from .extremes import Outliers
from .gaps import FilledGaps, HiddenMissing, MissingValues
from .labels import ClassBalance, ConflictingLabels, UnlabelledSegments
from .leaks import IdentifierLeakage, LabelLeakage
from .links import CorrelatedFeatures, DuplicateColumns
from .rows import DuplicateRows, UnusualRows
from .strings import BrokenText, JunkText, MixedTypes, SpellingVariants, StringLengths

# In the order in which a suite runs them.
CHECKS = [
    ColumnProfile,
    MissingValues,
    HiddenMissing,
    FilledGaps,
    DuplicateRows,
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
    ClassBalance,
    UnlabelledSegments,
    CorrelatedFeatures,
    LabelLeakage,
    IdentifierLeakage,
]

__all__ = [c.__name__ for c in CHECKS]

"""The model: how good is it, where does it fail, and what does it rely on?"""

from .classification import ClassificationQuality, ConfusionMatrix
from .gaps import MissingPredictions
from .groups import GroupFairness
from .inside import FeatureImportance, ModelInfo, PredictionSpeed, TrainingCurve
from .multilabel import MultilabelQuality
from .over_time import QualityOverTime
from .probabilities import Calibration, GainsCurve, ThresholdExplorer
from .regression import RegressionErrors, RegressionQuality
from .rivals import BaselineComparison, ModelComparison
from .segments import SegmentHeatmap, WeakSegments

# In the order in which a suite runs them.
CHECKS = [
    MissingPredictions,
    ClassificationQuality,
    RegressionQuality,
    BaselineComparison,
    QualityOverTime,
    WeakSegments,
    SegmentHeatmap,
    ConfusionMatrix,
    ThresholdExplorer,
    GainsCurve,
    Calibration,
    RegressionErrors,
    FeatureImportance,
    TrainingCurve,
    PredictionSpeed,
    ModelInfo,
]
# These need settings, so no suite includes them.
CONFIGURED = [GroupFairness, ModelComparison, MultilabelQuality]

__all__ = [c.__name__ for c in CHECKS + CONFIGURED]

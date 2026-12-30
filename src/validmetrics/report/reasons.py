"""Why a problem matters, in one plain sentence for each check. The page shows it below what was
found, so that nobody has to know the check to know what is at stake."""

from __future__ import annotations

REASONS = {
    # ---- data quality ----
    "MissingValues": "Rows with gaps are filled with a guess or dropped, so the model learns less "
    "from this column than it seems.",
    "HiddenMissing": "A model takes these values for real ones, and averages and ranges are wrong.",
    "FilledGaps": "A value that was filled in looks like a measurement. It hides how much is "
    "unknown, and it makes the column seem steadier than it is.",
    "RepeatedIds": "When one case has two rows, it counts twice, and a join on this ID multiplies "
    "rows.",
    "BrokenRules": "At least one of these columns is wrong in these rows, and nothing else shows "
    "which.",
    "DateGaps": "With days missing or in the wrong place, totals and trends are off, and the model "
    "never sees what really happened then.",
    "FutureDates": "Such a date can't be right, and every age or duration made of it is wrong too.",
    "DuplicateRows": "Repeated rows count more than others, and scores look better when copies end "
    "up in both training and test data.",
    "DuplicateColumns": "A copy adds no information, and it splits the importance of the feature "
    "in two.",
    "ConflictingLabels": "For the same inputs, at least one of these labels is wrong. That limits "
    "how good any model can get.",
    "ConstantColumns": "A column that never changes can't help to predict anything. It may also be "
    "a source that stopped working.",
    "MixedTypes": "Many models can't use such a column, or treat every number in it as a category.",
    "SpellingVariants": "The model sees one category as several, and learns less about each.",
    "JunkText": "These values carry no meaning, but a model treats them as categories.",
    "BrokenText": "Damaged text doesn't match the correct one, so one value counts as two.",
    "StringLengths": "Text that was cut off or run together no longer says what it should.",
    "Outliers": "A few extreme values can move averages, scaling and the fit of a model.",
    "UnusualRows": "Models are unreliable on rows that are unlike most others.",
    "ClassBalance": "A model can score well by ignoring the rare class.",
    "UnlabelledSegments": "The model learns little about these groups, and the scores hide it.",
    "CorrelatedFeatures": "Two features that say the same make importances hard to trust.",
    "LabelLeakage": "The scores look excellent, but in real use this information is not there yet.",
    "IdentifierLeakage": "The model can learn the order of the rows instead of the real pattern.",
    # ---- split ----
    "SampleSize": "With few rows, a score can be good or bad by luck.",
    "RowOverlap": "The model has already seen these rows, so its score looks better than it is.",
    "IndexOverlap": "The model may recognise these cases instead of judging them, so its score "
    "looks better than it is.",
    "DateOverlap": "The model is tested on a time that it already knows. New data will be harder.",
    # ---- drift ----
    "SchemaMatch": "The model may stop with an error, or get the wrong values without anyone "
    "noticing.",
    "FeatureDrift": "The model gets data unlike what it learned from, so its answers may be worse.",
    "MultivariateDrift": "Taken together, the rows look different from those the model learned "
    "from.",
    "NewMissingValues": "New gaps often mean that something broke on the way, and the model never "
    "learned to handle them.",
    "CorrelationChange": "The model relies on how features go together, and that is no longer the "
    "same.",
    "NewCategories": "The model has never seen these values, so it ignores them or guesses.",
    "OutOfRange": "The model has never seen such values, so its answers there are guesses.",
    "ValueSpikes": "So many equal values are rarely real. The model takes them for measurements.",
    "LabelDrift": "What you predict is more or less common than before, so old thresholds and "
    "scores may no longer fit.",
    "NewLabels": "The model can't predict a class that it never saw, so it is wrong on all of "
    "these rows.",
    "PowerChange": "What the model learned from this feature may no longer be true.",
    "PredictionDrift": "The model answers differently than before, which changes every decision "
    "that is based on it.",
    # ---- model ----
    "MissingPredictions": "Rows without an answer are missing from every score, and they are often "
    "the hard ones. An answer from another row makes the scores wrong.",
    "ClassificationQuality": "The model is right less often than its earlier score promises.",
    "RegressionQuality": "The model's errors are larger than its earlier score promises.",
    "MultilabelQuality": "The model misses labels, or adds wrong ones.",
    "BaselineComparison": "If a simple rule does as well, the model is not worth its cost.",
    "QualityOverTime": "If this goes on, the model will soon be worse than its score says.",
    "WeakSegments": "The average hides a group of rows where the model is much less reliable.",
    "GroupFairness": "Some groups get worse answers than others.",
    "Calibration": "A probability of 80% does not mean 80%, so decisions based on it are off.",
    "ConfusionMatrix": "Some classes are often taken for another one.",
    "RegressionErrors": "The errors don't cancel out, so totals and averages of the predictions "
    "are off too, for all rows or for the small and large amounts.",
    "TrainingCurve": "The extra rounds only teach the model the noise in its training rows.",
    # ---- batch and rules ----
    "BatchSize": "A batch with too few or too many rows is often incomplete, or was sent twice.",
    "BatchDates": "Old or missing data makes every other result here say little about today.",
    "RowRules": "These rows break a rule that you set yourself.",
}


def reason(check_id: str) -> str:
    """Also for a check of one group, such as ``MissingValues.by.region``. Empty for your own."""
    return REASONS.get(check_id.partition(".")[0], "")

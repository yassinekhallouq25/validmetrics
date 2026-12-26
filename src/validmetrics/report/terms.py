"""What the technical words in a report mean, in one line each. The page explains them on hover."""

from __future__ import annotations

TERMS = {
    # ---- drift: how large is the change? ----
    "Wasserstein distance": "How far the values moved on average, measured in standard deviations.",
    "Energy distance": "How far apart two sets of numbers are, measured in standard deviations. "
    "0 means the same.",
    "PSI": "Population stability index: compares the share of rows in each range or category. "
    "Above 0.2 is usually called a clear change.",
    "Jensen-Shannon distance": "How different two distributions are, from 0 (the same) to 1 "
    "(nothing in common).",
    "KL divergence": "How badly the old distribution describes the new one. 0 means the same, and "
    "it has no upper end.",
    "Hellinger distance": "How different two distributions are, from 0 (the same) to 1 (nothing "
    "in common).",
    "Total variation distance": "The share of rows that would need another value to make both "
    "distributions the same.",
    "Cramér's V": "How strongly two categories go together, from 0 to 1. For drift, the second one "
    "is which dataset a row is from.",
    "Drift strength": "The measured change divided by its limit. From 1 on, it counts as drifted.",
    # ---- drift: could the change be chance? ----
    "Kolmogorov-Smirnov": "Tests whether two sets of numbers come from the same distribution, "
    "at the point where they differ most.",
    "Anderson-Darling": "Tests whether two sets of numbers come from the same distribution, with "
    "extra weight on the highest and lowest values.",
    "Cramér-von Mises": "Tests whether two sets of numbers come from the same distribution, over "
    "their whole range.",
    "Mann-Whitney": "Tests whether values on one side tend to be higher than on the other.",
    "Welch's t": "Tests whether two averages differ. With few rows and a long tail, it finds a "
    "difference too often.",
    "Maximum mean discrepancy": "Tests whether rows are closer to others of their own dataset "
    "than to those of the other one.",
    "Chi-squared": "Tests whether each category is as common in both datasets.",
    "G test": "Tests whether each category is as common in both datasets, much like chi-squared.",
    "Fisher's exact": "Tests whether two categories are as common in both datasets. Also right "
    "with few rows.",
    "Z test": "Tests whether a share is the same in both datasets.",
    # ---- quality of classes ----
    "F1 (macro)": "Precision and recall in one number, averaged over the classes. 1 is perfect, "
    "and a rare class counts as much as a common one.",
    "F1": "Precision and recall in one number. It is only high when both are, and 1 is perfect.",
    "precision": "Of the rows predicted as a class, the share that really are that class.",
    "recall": "Of the rows that really are a class, the share that the model found.",
    "balanced accuracy": "The average recall of the classes, so that a rare class counts as much "
    "as a common one.",
    "Matthews correlation": "How well predictions and truth agree, from -1 to 1. Guessing gives 0.",
    "average precision": "How high precision stays while recall grows. 1 is perfect, and guessing "
    "gives the share of positives.",
    "true positive rate": "The share of real positives that the model finds.",
    "false positive rate": "The share of real negatives that the model wrongly calls positive.",
    "true negative rate": "The share of real negatives that the model leaves alone.",
    "false negative rate": "The share of real positives that the model misses.",
    # ---- quality of probabilities ----
    "ROC curve": "One point for each threshold: how many positives you catch, against how many "
    "false alarms you cause. The closer to the top left, the better.",
    "ROC AUC": "The chance that a random positive gets a higher score than a random negative. 0.5 "
    "is a coin flip, and 1 is perfect.",
    "AUC": "How well scores tell two groups apart. 0.5 is a coin flip, and 1 is perfect.",
    "log loss": "Punishes probabilities that are sure and wrong. 0 is perfect.",
    "Brier score": "The average squared gap between the probability and what happened. 0 is "
    "perfect.",
    "decision threshold": "The probability from which a row is called positive.",
    "lift": "How many times more positives you find than with a random pick.",
    "KS": "Kolmogorov-Smirnov: the largest gap between the share of positives and the share of "
    "negatives above one score.",
    # ---- quality of numbers ----
    "RMSE": "The typical size of an error, in the unit of the label. Large errors count more.",
    "mean absolute error": "The average distance between the prediction and the true value.",
    "mean percentage error": "The average error as a share of the true value.",
    "R²": "How much of the differences between rows the model explains. 1 is perfect, and always "
    "saying the average gives 0.",
    "kurtosis": "How often errors are extreme. A normal distribution has 0, and more means more "
    "extreme errors.",
    # ---- words in the advice ----
    "overfitting": "The model learned its training rows by heart instead of the pattern in them.",
    "imputing": "Filling gaps with a guess, such as the average.",
    "sentinel values": "Made-up values that stand for a gap, such as -999.",
    "encoder": "The step that turns categories into numbers for the model.",
    "cross-validation": "The data is cut into parts, and each part is predicted by a model that "
    "has not seen it.",
    "Spearman": "Compares the order of values instead of the values themselves, so that curved "
    "relations count too and a single extreme value can't decide.",
    "correlation ratio": "How much of the differences in a number the category explains, on the "
    "scale of a correlation from 0 to 1.",
    "correlation": "How strongly two columns go together, from 0 (not at all) to 1 (one tells the "
    "other). Below 0, one goes up while the other goes down. Categories count too.",
}


def used_in(text: str) -> dict:
    """The terms that a text may contain, with what they mean."""
    text = text.casefold()
    return {term: meaning for term, meaning in TERMS.items() if term.casefold() in text}

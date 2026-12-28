# Changes

## 0.14.3

Another search for mistakes, this time at the edges: models that have no answer for some rows, numbers that are infinite or missing, a reference with nothing to compare with, batches that come late, messages that get lost. There are no new checks. On ordinary data, all verdicts are the same as before.

**Make your `Reference` again if your model leaves out some rows.** It stored the text "None" where the model had no prediction. That made the scores before too low, so a model that got a lot worse could still pass. Do the same if you use `every=` and one week of your training data has hardly any labels: that week could make any score normal.

**No answer is not a good answer**

- `ModelComparison` could put a model first that had no answer at all: with a threshold, a missing probability counted as the negative class. The same happened to a model whose score was no number. Both are left out now, with the reason.
- `MissingPredictions` said that every row has a prediction when a model returned a list with `nan` between its texts. It also warns now when a prediction is the text "nan", which `astype(str)` makes of a gap.
- `FeatureImportance` named the most important feature of a model that never answered. Now it only looks at rows with an answer.
- `TrainingCurve` passed a boosted model that has no number for some rows after its last rounds.
- When the reference had no predictions, `MultilabelQuality` was skipped, even with every label of the batch wrong. Now only the comparison is missing.

**A few rows don't speak for all**

- With 200 predictions and two probabilities, a limit on ROC AUC held and `Calibration` passed. `MultilabelQuality` passed on one right answer when the other 99 rows had no prediction.
- Where a score is judged, by your limit or against the reference, 95% of the rows with a label have to be behind it now, or the check warns. A metric of your own goes by the rows that your function got. And a limit that compares with the reference needs 95% of the rows there too. To allow more gaps: `.expect("prediction_coverage", vm.gte(0.8))`.
- All checks that score rows say how many have no prediction, and tell how many are behind their score, under the same names: `evaluated_rows`, `prediction_coverage`, `proba_coverage` and others. [What a pass covers](docs/CHECKS.md#what-a-pass-covers) has the list.
- `PredictionDrift` was skipped when a batch came without probabilities, although it had predictions. It compares the predicted classes then. And it warns when fewer than 95% of the rows on one side have a prediction.
- With `Reference(..., every="7D")`, one week with four labels in it could make an F1 of 0 normal, and after that no batch was ever too bad. Now a normal score is only learned from weeks with at least 30 scored rows.
- Rows whose true value is 0 have no percentage error, so a limit on `mape` could rest on a single row. It warns about them now.
- `SampleSize` looks at the size of the reference too.

**No pass without a number**

- A score of your own that came out infinite, such as after a division by zero, kept to a limit like `gte(0.99)`. That limit counts as not tested now, and the check warns. The result, the export and the page all say that there is no value.
- An infinite cost hid the gap between two groups, so `GroupFairness` and `QualityOverTime` passed. Now it is an error that says what your function returned.
- A limit on `relative_bias` goes by what was measured, also when chance could explain it.
- A score of your own can't be called `f1`, or like any other number of its check. It took the place of the real one.

**Alerts**

- A message that didn't get through was lost. Now the next call sends it, each channel and address hears everything once, and "fine again" only goes to those who heard of the alert. The history has to be a folder for that.
- A batch that came late sent old news, and the next one said that it was fine again. Now people hear of what is open after the latest batch. `result.late` says when one was late.
- One new category hid every check that stopped with an error, also when the reason was a mistake in your own function. A broken batch only explains errors that are about the same thing now.
- An alert stays open while its check is skipped, or was fine only once. `result.pending` names those, and `raise_if_alert(include_pending=True)` stops for them too.
- After one batch dated 2099, `overdue()` would have said nothing until then. A batch whose date can't be yet counts for the day it was checked. In `BatchDates`, one row from 2099 no longer makes an old batch look new.
- Two jobs can use the same folder: the second one waits. A file in there that can't be read stops the monitor, because an open alert could be in it.

[Send alerts to people](docs/PRODUCTION.md#send-alerts-to-people) explains the rest.

**What stopped a check, or counted wrongly**

- A report stopped when a model of amounts only returned `nan`, or had `None` among its amounts. A `pd.NA` among probabilities stopped every check on predictions.
- A missing value and the text "(missing)" were one category. `GroupFairness` took them for the same group, and a change from one to the other was no drift.
- An infinite number or a list in a feature stopped `GroupFairness` and `SegmentHeatmap`. Such rows are a group of their own now. `SegmentHeatmap` also takes a column that is no feature.
- With older versions of pandas, `QualityOverTime` stopped at thirty years of data. And it gave periods of less than a minute the same name.
- In `MultilabelQuality`, a gap inside a list was a label called "None". And the result says so when 1 and "1" are both there: they count as the same label, [as in all checks](docs/GUIDE.md#good-to-know).
- `ThresholdExplorer` only tried 0, 0.01, 0.02 and so on. Now it finds the best threshold among all probabilities.
- `ConflictingLabels` took a missing prediction for another class.
- A batch with a single class has a log loss now, and `StatisticsChange` shows the averages of a column that was constant before.
- A limit such as `.expect("reference_f1", vm.gte(0.8))` ended in an error when there was no reference. It counts as not tested now.

**The report says what is**

- Accuracy that fell from 100% to 0% "got worse by 298.5%". `QualityOverTime` now gives the first and the last period, and how many percentage points are between them. Its limits judge what they did before.
- The overview no longer says that columns are missing when there is a new one, or that a score was about the same on the reference when it went from 0.00 to 0.95.
- With `control`, `GroupFairness` said that accuracy is 100% for every group when it was 0% for all of them at another level.
- With more than 15 classes, the confusion matrix has a column for all other predictions, so that each row adds up.
- `RegressionErrors` could list an error under the wrong direction when there were few.

**If you change the package:** `tests/test_any_data.py` and `tests/test_any_model.py` say what has to hold for any data and any model, and look for something that breaks it. They need Hypothesis, which `pip install -e ".[dev]"` brings.

## 0.14.2

This version has no new checks. It is the result of a search for mistakes in the whole package.

**The same answer, however a column is stored**

- A regression model of CatBoost counted as a classifier, unless you said `task="regression"`. Its F1 of 0 passed. Now it is judged by its errors.
- One blank cell turns 0 and 1 into 0.0 and 1.0, and `pd.get_dummies` gives 0 and 1 or False and True, depending on the version of pandas. All of that counted as drift, as new categories, or as an F1 of 0.
- `RowOverlap` missed training rows in the test data when one side had dates as text, or numbers in another type.
- Numbers that came from a database as `Decimal`, or as Python objects, counted as categories. So `Outliers`, `OutOfRange` and `HiddenMissing` saw nothing in them. Your model, your own rules and your own costs still get the table exactly as you passed it.
- A rule for zip codes failed on nearly every row as soon as one of them was missing.
- Long IDs whose last digits differ no longer count as the same one.

**In production**

- `Reference(data, model, every="7D", suite=my_suite)` learns how much a normal week differs with your own checks. Before, what the ready-made ones had learned was used for yours, and a jump of 12 degrees could pass. If you have a suite of your own, make your reference again. A warning tells you when that is needed.
- A reference with times in milliseconds could be saved, but not loaded again.
- When a job runs twice for the same date, only the second run counts, on the page and in `to_frame()` too. With other `tags`, both stay.
- A batch of 7 April in Paris was called 6 April.
- `every="7"` was read as 7 nanoseconds. Now it is an error.

**What used to stop a check, a report or a release**

- Values in a narrow range, such as the latitudes of a city: `WeakSegments`, `SegmentHeatmap` and `GroupFairness` could not run, and the axis of a chart had the same number several times.
- A placeholder such as 1.8e308, a category called "(other)", a column "note: length" beside a text "note", half an emoji, or a check of your own that returned NaN or forgot `super().__init__()`.
- `BaselineComparison` never let a perfect model pass when a small tree is perfect too. That is a warning now.
- The recall of a class was 0 when the batch had no row of it, such as a day without fraud. Now it is unknown, and a limit on it counts as not tested.
- A report for which no check fits was a blank page. Now it says why.

**Easier to use**

- `rules.in_range` takes dates too.
- Names of columns and checks can come in any kind of list, such as `cat_features=df.select_dtypes("category").columns`, `.only(["age", "plan"])` or `suite.without(["LabelDrift"])`.
- More errors say what to do. When a model fails, the error tells what it was given.
- `suite + check` no longer changes the limits of the first suite with those of the new one.
- `DuplicateColumns` takes 1 second for 300 columns, not 28. `MultivariateDrift` stays fast on a busy machine.
- On the command line: `--version`, a hint for files with a semicolon between the columns, and folders are made when they are missing.

**The report leads from one problem to the next.** It lists the problems first, puts those with the same cause together, and says what to do before the details. A button leads to the next problem, the list follows where you are, and on a phone there is a way back to it. The package has a logo now.

## 0.14.1

**Fewer alerts on real data.** On 30 weeks of real flights, 0.14.0 had a drift alert in 29 of them, because the weather is another one every week. Now there are two alerts, and both are about something: a hot July that the model had never seen, and scores that fall from September on. [examples/flights.py](examples/flights.py) shows it.

- `Reference(data, model, every="7D")` checks each week of the training data against the others, and learns how much normal weeks differ. Limits that they would break give way. Drift gets one limit for each feature.
- An alert is over when its check was fine twice in a row, and no longer after once. A value close to its limit made news every week.
- `OutOfRange` only skips the wait when values are far off, such as cents for euros. A few degrees more are no broken data.
- The summary of `MultivariateDrift` names the feature that gives it away most.
- `IdentifierLeakage` no longer reports the position of rows that are sorted by date. It is the date once more.
- `BatchSize(earlier=...)` was `BatchSize(usual=...)`.

## 0.14.0

**For models in production.** [From release to production](docs/PRODUCTION.md) explains all of it.

- `Monitor` checks one batch after the other, keeps the results, and says what needs someone. Broken data is an alert at once. Everything else has to fail twice in a row.
- `Reference` keeps a sample of the training data in one file, with what the model said and what it relies on.
- New checks: `BatchSize` for batches that are empty, too small or too big, and `BatchDates` for old files and missing batches. A batch of 30 rows instead of 20,000 used to pass `monitoring_suite()`.
- `monitor.overdue()` tells when a batch never came.
- `release_suite()` has the checks before a model goes live.
- `about={"Model version": "churn 3"}` in `run()` keeps that with the report, in the page and in the JSON.
- `FeatureDrift(importance=...)` judges drift by how much the model relies on what drifted. `Monitor` does this by itself.

**With other tools**, in `validmetrics.integrations`: MLflow (reports, the reference, the history, and an alias that only a model that passed gets), Slack and email.

**On the command line:** `validmetrics reference`, `monitor` and `overdue`, and `--about` for `run`.

`SchemaMatch` now says in its summary which columns are missing. `History` takes any object that can keep texts, not only a folder.

## 0.13.0

**The package is now called `validmetrics`.** It was `mlassay` before. Write `import validmetrics as vm`, and `validmetrics run` on the command line. Nothing else changed: the checks, their results and your saved runs stay the same.

The docs are now in parts: a short README, [a user guide](docs/GUIDE.md), [all checks](docs/CHECKS.md), and [how to work on the code](CONTRIBUTING.md).

## 0.12.0

**The label is checked like any other column.** Hidden gaps, spelling variants, mixed types and the other checks on strings look at it too, and so does `Outliers` when it is an amount.

- `MixedTypes` also finds numbers that are stored as text in some rows only, such as 1 and "1", and gives the line that repairs them. To a model, these are two categories. In between two versions, a check called `LabelAmbiguity` did this for the label. Use `MixedTypes` instead.
- When you predict an amount, no score counts labels such as "unknown" or infinity, and a warning says how many there are. `MissingPredictions` counts them apart from labels that have not arrived yet. They used to break several checks. Names where amounts should be stop the run with a message.
- Amounts that are stored as text give a warning, because each of them counts as a class of its own.

**Code to copy only changes what is wrong for sure.** Some of it would have damaged data that was right. What can be right is now for you to check first, and no code replaces it.

- `SpellingVariants` and `NewCategories` offered to merge A-15 and A15, 'AA' and 'Aa', or 'valide' and 'validé'. They still show them. The code only merges the same words, such as 'New York' and 'new-york'. 1.5 and 15, or the grades A- and A, no longer count as spellings of one category.
- `HiddenMissing` offered to delete the 'none' beside 'mild' and 'severe', the -1 beside 0 and 1, a price of 999, and the date 1900-01-01. Now such values are under "Check first", or among what was not checked when they are as common as a category. To have them replaced, name them in `also`, which takes dates too. A "-" beside "+" is no gap.
- `MixedTypes` offered code that made gaps of '1,200' and 'V57', and 7 of the code 007. Now it does so only when nothing gets lost. It also offered to turn a column into text, which made the text "nan" of its gaps.
- `JunkText` offers no code any more, and an emoji or a '€' is no junk.
- Marks that make another letter no longer count as accents. The Japanese words for bus and pass were one category.
- The code for dates with a time zone runs. It used to stop with an error.

**Drift methods**

- `cramer_von_mises` always found drift in whole numbers when one side had more rows than the other. `anderson` was wrong a little too often about them.
- `epps_singleton` is gone. It broke on a column of mostly zeros, and found drift in every second column when one side had few rows. Use `mmd`.
- Each test that you can name is now simulated in the tests of the package: with a small batch that did not change, it may not be wrong more often than its limit says.

**Small batches**

A batch of 100 to 500 rows that did not change could look bad against a large reference. These checks now tell that from a real change:

- `CorrelationChange` warned when the few rows that link two columns were not in the batch, such as those where both are missing.
- `PowerChange` warned when a class had only a handful of rows. To see a real loss of power, it takes about 500 rows with a class of 20%, and 1,000 with a class of 5%. With fewer than three rows of a class, it is skipped.
- With fewer than 2,500 rows, the power of a feature is the average of up to five cross-validations, because one of them can be lucky. That goes for `LabelLeakage` and `IdentifierLeakage` too, so their numbers move a little.
- `ClassificationQuality` warned when none of a few rare rows was found, although the model finds few of them on the reference too.

**A pass that says little says so.** With too few rows, a check can pass although a real change would have gone unnoticed. `ClassificationQuality`, `RegressionQuality`, `MultilabelQuality` and `PowerChange` now say what would have stood out, the overview names them, and `result.weak` has the reason. `ClassificationQuality` also shows the rows of each class.

**Stop a pipeline**

- `raise_if_failed(warnings=True)` and `--fail-on warn` also stop at a warning about your data. `report.doubts` has these warnings, and the report shows all of them, also the one about a train and a test set that changed places.

**Also**

- The list on the left of a report counts skipped checks as skipped, not as "for information".
- A single result prints in one line.
- Each file of checks has its own file with tests.

## 0.11.0

**A pass means that something was checked.** Checks used to pass over what they could not look at. Now they say so.

- A check that goes through features, groups, periods or rules names the ones it left out, and why. `result.left_out` has them, and the new metric `coverage` lets you insist on all: `.expect("coverage", vm.eq(1))`.
- With nothing left to check, a check is skipped instead of passed. That goes for empty columns, rows without a label, an ID or a date, rules for a column without values, and groups that no check could judge.
- When a limit of yours can't be tested, such as one on ROC AUC without probabilities, the check needs a look and says why. With `.require()` it fails.
- `GroupFairness` tells how often each group gets the positive class when that differs a lot. It has no limit on it until you set one.

**Results that were wrong**

- Two rules of the same kind for one column, such as two `in_list`, overwrote each other. Rules for lists are now called after their values: `is one of 'a', 'b'`.
- Dates from different time zones were compared by what their clocks showed. Dates without a zone count as UTC.
- The G test and chi-squared stay right when every category has only a few rows. The Anderson-Darling test and MMD can flag a feature in a table of any width.
- The Brier score for three or more classes adds up all classes, as in scikit-learn.
- The log loss counts rows of a class that the model never learned.
- `GroupFairness` with `control` only compares groups at the same level.
- `DuplicateColumns` looks at all rows before it calls a column a copy.
- `LabelLeakage` also finds dates and gaps that give the label away.
- `ClassBalance` no longer warns about 40 classes that are all equally common.
- The report says that quality dropped only when it is worse than on the reference.
- `is_json` rejects NaN and Infinity.

**Input**

- A label that holds both 1 and "1" gives a warning, and two datasets with different tasks an error.
- Probabilities that seem to belong to another class give a warning instead of an error.

**For your own code**

- `vm.Coverage`, for checks of your own.
- Exports have a `schema_version`.
- The code is in more and smaller files, one for each subject. In `calc/`, for example, `stats.py` became `counts.py`, `ranges.py`, `distances.py`, `significance.py` and `drift.py`. The tests have the same folders as the package. The README has [a map](CONTRIBUTING.md#how-the-code-is-organised).

## 0.10.1

- Skipped checks show in the top line of the report and have their own filter.
- A name for a check, to use the same one twice: `.named("Price drift")`.
- Classes that the model never learned count in F1. Rows without a probability still count for it.
- Every check measures first, and then shows. `result.data` has the numbers behind the charts.

## 0.10.0

- A run in which nothing was judged is no pass, and `.require()` makes a check count.
- `MissingPredictions`, for rows without a prediction.
- The report says what it took as your task. Mix-ups in the input stop the run with a message.

## 0.9.0

- A correlation matrix, and one of the correlations that changed.
- More plots for the model, and a list of all plots.
- Dates that stand for a gap, such as 1900-01-01.

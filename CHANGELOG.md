# Changes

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

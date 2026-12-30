# Changes

## 0.14.3

Another search for mistakes, this time at the edges: models that have no answer for some rows, numbers that are infinite, missing, very long or very small, batches that come late or empty, messages that get lost. There are six new checks, for problems that nothing noticed. Some default limits are better ones now, the report says why a problem matters, and there is a live dashboard.

**What can change for you**

- `trained_on` takes True, False or None, also those of NumPy. 0 and 1 give an error.
- `MissingValues` and `NewMissingValues` count sparse columns correctly with pandas 2. Before, 60% missing could be told as 100%, and a rise from 0% to 60% as none. A sparse label works with every check.
- `BrokenRules` takes seconds, and no longer minutes, for a table with many columns of nearly nothing but zeros.
- Checks work with a dense copy of a sparse column, so pandas no longer warns about slow or changing ways to join them. A model still gets the table as you gave it. That takes memory for every zero as well: the guide says how much a wide table needs, and `examples/memory.py` measures it.
- The WAPE of very large whole numbers rests on the amounts themselves, and no longer on their distance to the smallest one.
- Whether rounded probabilities add up to 1 is judged row by row, by what rounding can do to each number with its decimals or digits. What can't come from it is refused, however small the difference is. Other rows are corrected, and no probability leaves the range that its rounding allows. The checks tell how many rows were corrected (`rebuilt_probas`) and which scores use them. With two classes, the positive one counts as you gave it, also where the other one is missing. Where the positive one is missing, it is what the other one leaves over, and 0.8 leaves exactly 0.2. Only 1 leaves nothing. Before, such a row was left out, and a wrong prediction with it.
- With two classes, probabilities in a `float32` or `float16` column count as the decimal numbers that they stand for, so 0.7 reaches a threshold of 0.7. Before, it was read as 0.699999988, and the row got the other class. Each number is the one that NumPy prints, however small it is. The type of each column decides, also of what `predict_proba` returns, and a saved `Reference` keeps it.
- Rounded probabilities are accepted alike with 16, 32 and 64 bits, such as three classes with 0.3 each. When the columns of the classes have different types, equal probabilities stay equal. Before, the type could choose the class. The order of the columns makes no difference to how a row is read. Beyond that, only a `float16` column gets the room of 16 bits when its rows don't add up to 1. Numbers that were turned into another type since then have to add up.
- When every class of a row has the same probability, the row has no prediction, and `MissingPredictions` tells why (`undecided_rows`). Before, the first class counted as the prediction. That made perfect scores out of rows that were rounded to nothing but zeros. `tied_rows` tells where some of the classes share the first place. `Calibration` leaves such undecided rows out of its gap and says how many there are. Of classes that share the first place, it no longer takes the first one.
- A failure that gives way to a warning says so: `result.original_status` is "fail", the summary tells why, and `Monitor.check(...).softened` names these checks. `Reference` asks whether the model learned from its rows when you didn't say. On the command line, that is `--trained-on`.
- In a `Monitor`, such a failure opens an alert when it gets worse than it was in the first batches, and it no longer ends one or counts as a good batch on the way there. With `Monitor(..., escalate=4)`, four of them in a row are an alert in any case.
- Complex numbers are compared with both of their parts. Before, 1+1j and 1+2j counted as the same, and `DuplicateColumns` could offer code that deletes one of two different columns. For all checks, they are categories.
- With `every=`, `DateGaps` tells how long the longest pause was, and which pause still counts as on time. Before, it said that a row came at least that often, also after one and a half times as long.
- `DuplicateColumns` tells copies from columns that only group the rows alike, such as a city and its code (`equivalent_columns`). Only copies warn and get code that drops them. Long whole numbers are compared digit by digit, also those that came as text, and True is not 1.
- `FeatureDrift` can find drift it missed before: with a small batch next to a large reference, and with `psi`, `kl`, `js`, `hellinger` or `tvd` on numbers with few different values. A named method can also score a little higher on small batches of such numbers.
- `IdentifierLeakage` looks at the row position unless at least 95% of the rows have a date.
- `BatchDates` compares with the newest date of all batches before, not only of the last one.
- Text dates with the month first are read the same way in both datasets when one of them shows the order.
- A share below 100% is never written as 100%.
- Text dates with a time such as 2:30 PM are read in one order for the whole column. Before, 13/01/2024 had the day first and 03/02/2024 below it the month. Spaces around a date no longer make it a gap.
- `rules.has_link` also finds `HTTPS://`. In MLflow, two classes such as `< 10 €` and `> 10 €` each keep their own number.
- The command line keeps codes in CSV files as they are written: `01234`, and `NA` among short codes in capitals. A saved reference that has them as numbers and gaps still works, and its batches are read the old way. Make it again to use the new way.
- `GroupFairness` warns when the recall of the positive class differs by 20 points or more between two groups, and chance does not explain it. Accuracy can be the same for both. To allow more: `.expect("recall_gap", vm.lte(0.3))`.
- `LabelLeakage` also looks at which text a row has, when at least 8 rows have the same one. Before, it only knew texts by numbers such as their length, and missed a text that gives the label away.
- `StringLengths` is skipped when no column has at least 20 different values. Before, it passed without looking at anything.
- `BaselineComparison`, `RegressionErrors`, and `ConfusionMatrix` with a limit of yours, warn when fewer than 95% of the rows with a label have a prediction.
- `UnlabelledSegments`, `WeakSegments` and `Calibration` search for groups on each half of the rows and measure them on the other, and compare with all rows. Before, only one half was searched, so it depended on how the rows were dealt out whether a group was found. A rule no longer has a second condition that adds nothing, and whole numbers have whole limits: "at most 1977" and not "at most 1977.5".
- `BaselineComparison` only warns when the model is less than 5% behind a small tree and surely better than a constant answer, or when its probabilities put the rows in a better order than those of the tree (`roc_auc`, `tree_roc_auc`, `order_certainty`). Then it tells you to look for a better threshold. Before, a good model of a rare class failed.
- When quality drops, two small trees tell whether the data got harder or the model knows its reference by heart. With one tree, the verdict could change with the seed.
- Numbers such as 20240301 count as dates and no longer as amounts, unless you say otherwise with `cat_features`. A saved reference with such a column should be made again.
- Numbers below 10,000 have no comma when they could be a year. Counts keep theirs.
- Numeric answers to custom row rules must be 0 or 1. Custom drift distances must be finite and nonnegative. Missing results retain their existing handling.
- A binary Brier limit always follows the positive class, even when a new label appears. Training curves preserve small errors on large targets.
- Row overlap compares numeric strings without rounding away digits. Date rules use the same local calendar for individual timestamps and columns, including the last fraction of a day.
- Automatic empty-batch alerts use a free check key. Clock tolerance no longer advances the stored freshness date into the next period.
- **Make your `Reference` again if your model leaves out some rows.** It stored the text "None" where the model had no prediction. That made the scores before too low, so a model that got a lot worse could still pass. Do the same if you use `every=` and one week of your training data has hardly any labels: that week could make any score normal.
- When fewer than 95% of the rows with a label have a prediction, `GroupFairness`, `QualityOverTime` and `WeakSegments` warn, like the checks that compare a score with a limit. To allow more gaps: `.expect("prediction_coverage", vm.gte(0.8))`.
- `coverage` of `GroupFairness`, `QualityOverTime` and `GroupBy` is lower when a group or a period could not be judged at all. Before, nobody heard of it.
- `LabelLeakage`, `IdentifierLeakage`, `WeakSegments` and others can find something in a column of long IDs or in a very small unit, where they saw nothing.
- An empty batch is an alert, whatever your suite looks at.
- A column exactly at its drift limit has drifted, in every check. A threshold that can't be one, such as 5 for a p-value, is an error.
- A table with the columns 1 and "1" is refused, and so is a CSV file with two columns of one name.
- In `RowRules`, a function of yours that returns nan means "not good", and one that returns a text is an error. For `in_list`, 1 and "1" are the same, and a date without a time is the whole day. In JSON, `true` is not 1.
- `Report.to_frame()` calls a check by the name that you gave it, and `History.to_frame()` has one more column, `tags`.

- `ModelComparison` refuses two names that read the same, such as 1 and "1". Each model has to answer for all labelled rows, and not only for the 20,000 that are scored. The summary says when those are only a part.
- `RegressionErrors` gives information and no verdict for a single row. The bias is there, and its p-value has no value.
- `RowOverlap`, `IndexOverlap`, `NewLabels` and all scores compare numbers exactly. They took 1e12 and 1e12 + 0.5 for the same number when there was a reference.

**What more checks notice**

Real tables were damaged in 42 ways that happen in practice. These are the ones that nothing or no fitting check noticed:

- `SpellingVariants` names likely typos (`likely_typos`), such as 'Marreid' for 'Married'. `NewCategories` says which known category a typo looks like.
- `MixedTypes` finds rows that repeat the names of the columns (`header_rows`), and offers code that removes them.
- `BrokenText` finds long numbers that a spreadsheet cut short, such as 1.23457E+11, and errors of formulas, such as #REF!. It looks at the ID too, and the summary shows the worst damage.
- `SchemaMatch` warns when IDs or codes are written in another way (`changed_formats`), such as 1234 for 01234. That breaks joins without any error.
- `HiddenMissing` shows a 0 that lies far below all other values, such as a blood pressure of 0, for you to check.
- `MissingValues` tells which columns are missing in the same rows (`missing_together`), such as after a join that found no match.
- `Outliers` and `OutOfRange` find a sign too many, such as an age of -34.
- `DateGaps` finds dates where day and month changed places (`swapped_dates`).
- `MissingPredictions` finds rows whose class can't come from their probability (`contradicting_rows`).

- `MixedTypes` finds amounts with signs, such as $1,234.50, 12% or 1.234,50 €, and offers code that makes numbers of them, unless a column has several currencies.
- A feature that only counts the rows, such as the index that pandas writes into a CSV file, gives a warning. In two parts of one table it differs, so everything seems to have drifted.
- When only one of two datasets knows that a column is the label, the date or the ID, a warning says what to add. Before, the other one took it for a feature, and most checks were skipped.
- A label such as $1,234.50 gives a warning, or an error that says to make numbers of it first.
- When the reference has predictions and the batch has none, a warning says that nothing is said about the model.

**Fewer false alarms**

- `RowOverlap` and `UnusualRows` count two columns that say the same, such as centimetres and inches, as one.
- `WeakSegments` expects larger errors on larger amounts below zero too, such as costs written as -120.
- `FutureDates` and `BrokenRules` leave out dates that only stand for a gap, such as 9999-12-31. `HiddenMissing` tells about those.

**Better metrics**

- `Calibration` warns about groups whose probabilities are off (`excess_group_gap`), also when the model is right on average.
- `RegressionErrors` warns about a model that plays safe: too high for small amounts and too low for large ones (`lean_by_size`).
- `RegressionQuality` has `wape`, all errors as a share of all amounts. It works when some amounts are 0, where `mape` does not.
- `WeakSegments` and other checks that search for groups missed weak groups when a column had a different text in nearly every row, such as a name. That is fixed, so they can find more.
- Probabilities that were rounded to one decimal are accepted, with one column per class too.

**The command line**

- It reads files with a semicolon or a tab between the columns, a decimal comma, in Windows-1252 or UTF-16 as Excel writes them, and packed as `.gz`, `.bz2`, `.xz` or `.zip`. Before, it stopped with an error, or read them wrongly. It leaves out the column without a name in which pandas saved the index.
- When it can't read a file, it says which one.
- `python -m validmetrics` works too, for when the command itself isn't found.

**The report**

- `FilledGaps`, `HiddenMissing` and `ValueSpikes` name a value as it is in the data, so that you can look it up: 21.37 and not 21.4. `OutOfRange` and `Outliers` give a narrow range enough digits, such as 48.86 to 48.94.
- The sentences of `NewCategories`, `NewLabels` and `SchemaMatch` name what is new or changed, because a message in a chat has nothing else. When no group is much worse than the average, `WeakSegments` says so first.
- More plots: columns that are missing together, disguised gaps, values where one stands out, letters in each value, unusual rows among the others, a total against its parts, rows over time, new categories, suddenly common values, averages that moved, positives in each tenth of the scores, how often each probability comes up, groups where probabilities are off, and the average error from small to large predictions.
- An open problem says why it matters, above what to do.
- The advice of a check begins with what to do.

**A live dashboard**

- `vm.Dashboard("runs").serve()`, or `validmetrics dashboard --history runs`, shows all models on a page that updates itself: open alerts, late batches, what was found in each batch, and how the scores and the drift moved. It needs no other package, and only your own computer can open it unless you say otherwise. `save_html()` writes the same page to a file. See [A live dashboard](docs/PRODUCTION.md#a-live-dashboard).
- `Monitor` stores with every batch how often one comes and which checks can raise an alert, for the dashboard.

**New checks**

A test with 46 kinds of broken data showed what nothing noticed. Each of these warns and never fails by itself:

- `FilledGaps`: gaps that were filled with one value, such as the average.
- `RepeatedIds`: an ID that stands for more than one row.
- `BrokenRules`: a total that is not the sum or the product of its parts, or an end before its start. It finds the rules by itself.
- `DateGaps`: days or weeks without any row.
- `FutureDates`: a few dates in the future, in a column about the past.
- `ValueSpikes`: a number that suddenly many rows have, such as from a sensor that got stuck.

`integrity_suite()` has the first five, `drift_suite()` the last one, and `monitoring_suite()` has `RepeatedIds`, `BrokenRules` and `ValueSpikes`.

**Checks that notice more**

- `ClassificationQuality` also compares the ROC AUC with the reference. Probabilities can lose their order while the classes stay as good as they were.
- `RegressionQuality` also compares the mean absolute error. A few huge errors decided the RMSE, and hid that a typical error had doubled. Both are also compared when you have a limit of your own on `f1` or `rmse`. To judge by your limits alone: `.without_defaults()`.
- `PowerChange` warns when a feature tells the opposite of before.
- `MixedTypes` finds numbers with a decimal comma, such as 12,50, that were read as text, and has the code to change them.
- `RowOverlap` also finds rows that are nearly equal, such as after rounding.
- `vm.Dataset(..., trained_on=False)` says that the model never saw these rows. Then a drop next to them fails, and the checks no longer guess whether the model knows them by heart.
- `WeakSegments` expects larger errors on larger amounts. On 40 tables of amounts with nothing wrong in them, it warned about 30, and now about none.

**A pass means more, and code that removes rows is safe**

- A limit has to be a number. `vm.lt(None)` held for everything, so a column without any value passed. None, nan, texts and `vm.between(5, 1)` are an error now.
- There is code to remove rows only when they are copies. For equal rows that chance explains, there is none any more.
- `BrokenRules`, `FilledGaps`, `DateGaps` and `ValueSpikes` don't pass when they had nothing to judge, and they say which columns they left out.

**Better limits**

They were measured on 450 simulated tables and 226 real ones with nothing wrong in them, and on tables that were broken on purpose. [How chance is handled](docs/CHECKS.md#how-chance-is-handled) has the numbers.

- `ClassificationQuality`, `RegressionQuality` and `PredictionDrift` warn and no longer fail when the model only knows its reference rows by heart. With their training rows as the reference, 103 of 226 healthy models failed. Now 36 do, and 17 of those also lose against a small tree. To fail as before, set a limit of your own, such as `.expect("f1", vm.no_worse_than_reference(0.15))`.
- Whether the data got harder to predict, that check asks by the mean absolute error for amounts, and no longer by the RMSE. On the prices of real houses, a few huge ones hid that 15% of the prices were mixed up.
- `BaselineComparison` fails below a certainty of 10%, and no longer 20%. To be as good as the small tree is a warning, and to be as good as a constant answer still a failure.
- `WeakSegments` warns about errors in numbers when a segment is below 60% of the average quality, and no longer 70%. The limit for classes is still 80%.
- `NewMissingValues`, `DuplicateRows` and `OutOfRange` warn above 0.5%, and no longer above 1%. Chance is ruled out before that, so it hardly ever happens in healthy data. To go back: `.expect("max_rise", vm.lte(0.01), severity="warn")`, and in the same way `duplicate_share` and `max_outside_share`.
- `RegressionErrors` warns when predictions are too high or too low by 30% of a typical error, and no longer 50%.
- `UnusualRows` warns from 1.5% more unusual rows than normal, and no longer 1%. Most tables have a few.
- `Outliers` warns when 10% of a column are extreme, and no longer at 5%, which is normal for skewed columns. On the other hand, it now finds groups of up to 10% that lie far away from all other values. Before, 3% of the amounts in cents, or 99 for "not asked", passed.
- `psi`, `js`, `kl`, `hellinger`, `tvd`, `cramers_v`, `wasserstein` and `energy` also ask whether chance explains the change, unless you give a threshold. PSI flagged 59% of unchanged batches of 150 rows.
- `RowOverlap` allows one percentage point more than chance explains, in tables where some rows are equal by chance.
- scipy's remarks about how it calculates a p-value no longer appear.

**What a review of all checks found**

- A reference changed the current data. An RMSE of 0.5 became 0 on amounts around 1e12, IDs and rows that differ were shared, with code to remove them, and new classes were none. Now only drift and categories look past a difference, and only when it is a few steps of rounding.
- `OutOfRange`, `StatisticsChange` and `FeatureDrift` saw no move of 0.5 in numbers around 1e12 that lie within 0.3 of each other.
- Whole numbers beyond 2**53 lost their last digits. A model that was wrong by one in every row had an RMSE of 0, `ColumnProfile` showed no spread, and `IdentifierLeakage` missed an ID that gives the label away. Times as nanoseconds since 1970 overlapped in `DateOverlap` when they did not.
- `DuplicateColumns` had code to drop a column with '1' and '01' beside one with only 1. `MixedTypes` had code that rounded long numbers, or made one of two values.
- `ModelInfo` showed every setting of a model, also an `api_key`. Now passwords, keys and tokens are hidden, also inside of other settings, and of an object only its type is shown. The file of a `Reference` no longer holds the settings of models that a check compares.
- Seven checks stopped with an error when a table had both the columns 'note: length' and 'note: text length' beside a text called 'note'.

**No answer is not a good answer**

- `GroupFairness` and `QualityOverTime` left out the rows without an answer first, and then looked at which groups and periods there are. So a group for which the model had no answer at all was nowhere, and the check passed. Now they name what they could not judge, with the reason, and the chart shows all of the time. `GroupBy` also names the groups that only the reference has.
- `ModelComparison` could put a model first that had no answer at all: with a threshold, a missing probability counted as the negative class. The same happened to a model whose score was no number. Both are left out now, with the reason.
- `MissingPredictions` said that every row has a prediction when a model returned a list with `nan` between its texts. It also warns now when a prediction is the text "nan", which `astype(str)` makes of a gap.
- `FeatureImportance` named the most important feature of a model that never answered. Now it only looks at rows with an answer.
- `TrainingCurve` passed a boosted model that has no number for some rows after its last rounds.
- A drift function of yours that returned nan passed every column. Now that column counts as not checked.
- When the reference had no predictions, `MultilabelQuality` was skipped, even with every label of the batch wrong. Now only the comparison is missing.

**A few rows don't speak for all**

- With 200 predictions and two probabilities, a limit on ROC AUC held and `Calibration` passed. `MultilabelQuality` passed on one right answer when the other 99 rows had no prediction. Now 95% of the rows with a label have to be behind a score that is judged, or the check warns. A metric of your own goes by the rows that your function got. And a limit that compares with the reference needs 95% of the rows there too.
- All checks that score rows say how many have no prediction, and tell how many are behind their score, under the same names: `evaluated_rows`, `prediction_coverage`, `proba_coverage` and others. [What a pass covers](docs/CHECKS.md#what-a-pass-covers) has the list.
- With ten labelled rows in the reference, 34 of 100 models that had not changed got a warning, because all ten can be right by chance. Now at most 3 do, whatever the size of the reference.
- `Calibration` warned about 10 to 25% of the models with perfect probabilities in a batch of 20 rows. Now a gap has to be larger than chance explains, and a pass on few rows says that it means little.
- `PredictionDrift` was skipped when a batch came without probabilities, although it had predictions. It compares the predicted classes then. And it warns when fewer than 95% of the rows on one side have a prediction.
- With `Reference(..., every="7D")`, one week with four labels in it could make an F1 of 0 normal, and after that no batch was ever too bad. Now a normal score is only learned from weeks with at least 30 scored rows.
- Rows whose true value is 0 have no percentage error, so a limit on `mape` or `reference_mape` could rest on a single row. It warns about them now.
- `SampleSize` looks at the size of the reference too.

**No pass without a number**

- A score of your own that came out infinite, such as after a division by zero, kept to a limit like `gte(0.99)`. That limit counts as not tested now, and the check warns. The result, the export and the page all say that there is no value.
- An infinite cost hid the gap between two groups, so `GroupFairness` and `QualityOverTime` passed. Now it is an error that says what your function returned.
- A model that was perfect and got a lot worse with more rounds passed `TrainingCurve`, because a drop from 0 has no percentage. The curve now ends with the model as it is, also after early stopping and with your `threshold=`.
- A model of two classes that was always sure of A passed `Calibration`, although half of the rows had a new class C. The check looks at both classes now.
- A limit on `relative_bias` goes by what was measured, also when chance could explain it.
- A score of your own can't be called `f1`, or like any other number of its check. It took the place of the real one.

**Long, tiny and nearly equal numbers**

- 2**53 + 1 counted as 2**53. So rows with other IDs were duplicates, conflicting labels and shared rows, and the report had code to remove them. The command line now also keeps all digits of long IDs in a file with gaps.
- The other way round, `RowOverlap` missed shared rows when one file had a number as text, and older versions of pandas took 0.0 and -0.0 for two values. Times count to the microsecond.
- The small trees behind `LabelLeakage`, `IdentifierLeakage`, `PowerChange`, `BaselineComparison`, `WeakSegments` and `SegmentHeatmap` could not tell apart IDs of 11 digits, or lengths of a few micrometres in metres. So a perfect leak passed.
- Drift, averages and everything about errors come out right for numbers of any size. Beyond 1e154, some were infinite or 0, and a group with much larger errors passed.
- 0.1 + 0.2 is not quite 0.3 for a computer. Such a difference in the last digit is no drift and no new category any more. And 0.1 with 32 bits is called 0.1, not 0.10000000149011612.
- Arrays in the cells of a column are compared by all of their values.

**Alerts**

- A message that didn't get through was lost. Now the next call sends it, each channel and address hears everything once, and "fine again" only goes to those who heard of the alert. The history has to be a folder for that.
- An empty batch gave no alert when your suite had no `BatchSize`.
- A batch that came late sent old news, and the next one said that it was fine again. Now people hear of what is open after the latest batch. `result.late` says when one was late.
- One new category hid every check that stopped with an error, also when the reason was a mistake in your own function. A broken batch only explains errors that are about the same thing now.
- An alert stays open while its check is skipped, or was fine only once. `result.pending` names those, and `raise_if_alert(include_pending=True)` stops for them too.
- After one batch dated 2099, `overdue()` would have said nothing until then. A batch whose date can't be yet counts for the day it was checked. In `BatchDates`, one row from 2099 no longer makes an old batch look new.
- For batches of an hour, a day is a long time. A row from ten hours ahead made the next ten batches look old. If your dates have a time zone, such a row is left out now. And a computer with a wrong clock no longer holds back the messages of the others.
- Two jobs can use the same folder: the second one waits. A file in there that can't be read stops the monitor, because an open alert could be in it.

[Send alerts to people](docs/PRODUCTION.md#send-alerts-to-people) explains the rest.

**Your own rules**

- A gap in the other column stopped `in_column`, or counted as the word "None" in `has_words_from`. Now it is an empty list, however it is written.
- With pandas 3, `in_list` never found a date that was given as text, and `not_in_list` let every one pass. One decimal in the list made 2**53 of 2**53 + 1.
- In JSON, 1e400 was the same number as 2e400.
- `RowRules` says how many rows had something to judge: with 199 gaps and one wrong value, "99.5% of rows follow every rule" stood there.

**What stopped a check, or counted wrongly**

- A report stopped when a model of amounts only returned `nan`, or had `None` among its amounts. A `pd.NA` among probabilities stopped every check on predictions. With pandas 3, so did a column of bytes.
- A missing value and the text "(missing)" were one category. `GroupFairness` took them for the same group, and a change from one to the other was no drift.
- An infinite number or a list in a feature stopped `GroupFairness` and `SegmentHeatmap`. Such rows are a group of their own now. `SegmentHeatmap` also takes a column that is no feature.
- With older versions of pandas, `QualityOverTime` stopped at thirty years of data. And it gave periods of less than a minute the same name.
- In `MultilabelQuality`, a gap inside a list was a label called "None". And the result says so when 1 and "1" are both there: they count as the same label, [as in all checks](docs/GUIDE.md#good-to-know).
- `ThresholdExplorer` only tried 0, 0.01, 0.02 and so on. Now it finds the best threshold among all probabilities.
- `ConflictingLabels` took a missing prediction for another class.
- A batch with a single class has a log loss now, and `StatisticsChange` shows the averages of a column that was constant before.
- A limit such as `.expect("reference_f1", vm.gte(0.8))` ended in an error when there was no reference. It counts as not tested now.
- `TrainingCurve` ended in an error for the model that `lightgbm.train` returns.
- `History.add` takes a date as text too. A function where `RowRules` wants a rule, and a column whose name is `nan`, give an error that says what is wrong.
- Two quantiles such as 0.999999 and 0.9999991 had one name, and a feature called "the label" was lost in `CorrelationChange`.

**The report says what is**

- Accuracy that fell from 100% to 0% "got worse by 298.5%". `QualityOverTime` now gives the first and the last period, and how many percentage points are between them. Its limits judge what they did before.
- The overview no longer says that columns are missing when there is a new one, or that a score was about the same on the reference when it went from 0.00 to 0.95. It only says that quality held up when enough rows on both sides have a score.
- The page with all runs showed what a check had found before as if it were new, when the latest run didn't have that check. It says so now. Runs of one date have their tags beside them, and dates a year when they span one.
- With `control`, `GroupFairness` said that accuracy is 100% for every group when it was 0% for all of them at another level.
- With more than 15 classes, the confusion matrix has a column for all other predictions, so that each row adds up.
- `RegressionErrors` could list an error under the wrong direction when there were few.
- With a handful of very long texts in a column, the page had 16 MB. They are cut in its charts now.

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

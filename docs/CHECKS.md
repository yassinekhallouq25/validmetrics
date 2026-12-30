# Checks

64 checks for tables: 59 in five groups, and 5 that need settings from you. The limits are defaults; change them with `.expect(...)`. "Reference" is the data you compare with, usually the training set or an earlier batch.

- [All checks](#all-checks)
- [What a pass covers](#what-a-pass-covers)
- [Checks that know the rows](#checks-that-know-the-rows)
- [All plots](#all-plots)
- [The three packages side by side](#the-three-packages-side-by-side)
- [Where each Deepchecks check went](#where-each-deepchecks-check-went)
- [Where each Evidently metric went](#where-each-evidently-metric-went)
- [Not covered](#not-covered)
- [Weaknesses found in the originals](#weaknesses-found-in-the-originals)
- [How chance is handled](#how-chance-is-handled)

## All checks

With few rows, limits on separation scores and quality move to what chance cannot explain. So do the limits on equal rows in a table with few different values.

### Data quality

These look at one dataset on its own, such as your raw data before you split it. If you pass a second one, they ignore it. What changed between two datasets is under [Drift](#drift).

| Check | Question | Default limits |
|---|---|---|
| `ColumnProfile` | What is in each column? | For information |
| `MissingValues` | How complete is each column? | Missing values in the worst column: warns above 5%, fails above 50%; Rows with no values at all: warns if it is not 0 |
| `HiddenMissing` | Are gaps hidden behind values such as 'N/A', -999, 1900-01-01 or infinity? | Columns affected: warns if it is not 0 |
| `FilledGaps` | Does one value stand out in a column where all others are nearly unique? | Columns with a value that looks filled in: warns if it is not 0 |
| `DuplicateRows` | Are the same rows counted more than once? | Share of duplicate rows: warns above 0.5%, fails above 10% |
| `RepeatedIds` | Does an ID stand for more than one row? | Rows that repeat an earlier ID: warns if it is not 0; Rows with a repeated ID where a date is missing: warns if it is not 0 |
| `DuplicateColumns` | Do two columns hold exactly the same data? | Columns that repeat another: warns if it is not 0 |
| `ConflictingLabels` | Do identical inputs carry different labels? | Share of rows in conflict: warns if it is not 0%, fails above 5%; Share of rows with conflicting predictions: warns if it is not 0% |
| `ConstantColumns` | Do any columns hold a single value, or nearly so? | Constant columns: warns if it is not 0; Columns with a single value and gaps: warns if it is not 0 |
| `MixedTypes` | Does a column mix numbers and words, or store some of its numbers as text? | Columns with mixed types: warns if it is not 0; Rows that repeat the column names: warns if it is not 0 |
| `SpellingVariants` | Is one category written several ways? | Categories with several spellings: warns if it is not 0; Rare values one letter away from a common one: warns if it is not 0 |
| `JunkText` | Do any text values contain nothing but symbols? | Highest share of symbol-only values: warns above 0.1% |
| `BrokenText` | Did encoding or export problems damage any text? | Highest share of damaged values in a column: warns above 0.2%, fails above 5% |
| `StringLengths` | Are any values much longer or shorter than the rest of their column? | Highest share of unusual lengths: warns above 1% |
| `Outliers` | Which numeric columns have values far outside their usual range? | Values far beyond the rest of their column: warns if it is not 0; Highest share of extreme values: warns at or above 10% |
| `UnusualRows` | Are there rows that don't fit with the rest, even if each value looks fine alone? | Share of unusual rows beyond chance: warns at or above 1.5% |
| `BrokenRules` | Do some rows break a rule that all others follow, such as total = net + tax? | Rules that some rows break: warns if it is not 0 |
| `DateGaps` | Are there days or weeks without any row? | Stretches without a row: warns if it is not 0; Rows where day and month seem to have changed places: warns if it is not 0 |
| `FutureDates` | Do a few dates lie in the future, in a column about the past? | Dates in the future, in columns about the past: warns if it is not 0 |
| `ClassBalance` | Are the class proportions balanced? | Smallest class share: warns below 5%; Classes: warns below 2 |
| `UnlabelledSegments` | Are labels missing more often for some kinds of rows? | Worst group against all rows: warns at or above 20% |
| `CorrelatedFeatures` | Which features go together, and are any of them nearly the same? | Pairs above the limit: warns if it is not 0 |
| `LabelLeakage` | Can a single feature give the label away? | Strongest single-feature power: warns at or above 80%, fails at or above 95% |
| `IdentifierLeakage` | Can the row's ID, date or position predict the label? | Strongest power of an ID, date or position: warns at or above 20%, fails at or above 80% |

`HiddenMissing`, `MixedTypes`, `SpellingVariants`, `JunkText`, `BrokenText`, `StringLengths` and `Outliers` look at the label too. To leave it out: `vm.Outliers().ignore("price")`. `BrokenText` also looks at the ID, because a spreadsheet cuts long ones short: 123456789012 becomes 1.23457E+11.

`StringLengths` only judges columns with at least 20 different values. With fewer, a long name is just a long name. When there is no such column, the check is skipped.

Three of them offer code that changes values. It only touches what is wrong for sure:

- `HiddenMissing` replaces what can only be a gap, such as 'N/A', '?', 0000-00-00 or an age of -999. Under "Check first" is what can have a meaning of its own: a word such as 'none', 'NA' or 'missing', a '-', a -1 that comes right after 0, a 999, or a date such as 1900-01-01. Where it is a gap, name it: `vm.HiddenMissing(also=["none", 999, "1900-01-01"])`.
- `SpellingVariants` merges the same words, such as 'New York', 'new-york' and 'NEW YORK '. "Check first" says that the difference can matter: a space or a sign beside a digit (A15, A 15 and A-15), an accent ('valide' and 'validé'), two words written as one ('West Side' and 'Westside'), or the case of one or two letters ('AA' and 'Aa'). `NewCategories` goes by the same rules.
- `MixedTypes` also finds numbers with a decimal comma, such as 12,50 or 1.234,50, that were read as text. The code turns them into numbers, unless all have three digits after the comma: 1,200 can also be 1200.
- `MixedTypes` makes a column all numbers when nothing gets lost by it. An 'unknown' is no loss, but '1,200', '5+', 'V57', the code 007 and a 'free' that stands for 0 are. So is a long number that would be rounded, and so are two texts that would become one number, such as '1.1' and '1.10'.

In the label of a classification, and in a feature with up to 10 different values, words such as 'none' are often the name of a category, and so is -1 beside 0 and 1. There, they only count when they are rare, in less than 5% of the rows. When they are common, they are among what was not checked. A '-' doesn't count when the other categories are signs as well, such as '+'.

1.5 and 15, or the grades A- and A, don't count as spellings of one category at all.

`SpellingVariants` also names likely typos, such as 'Marreid' for 'Married': one letter wrong, missing or too many, or two that changed places. The word needs at least 5 letters. The typo is in at most 0.5% of the rows, and the right value in 30 times as many. It only looks where a few categories have at least 95% of the rows, because among names of people or places, two that differ by a letter are often two different ones. There is no code that replaces them, so look first.

`MixedTypes` also finds the names of the columns among the rows. That happens when two CSV files are put together with both of their first lines, and it makes a text of every number.

`HiddenMissing` shows a 0 under "Check first" when it lies far below all other values of a column, such as a blood pressure of 0. In a column of counts or amounts, others come close to 0, so there it is no gap. A 0 in more than 20% of the rows is taken to mean "none".

`MissingValues` tells which columns are missing in the same rows (`missing_together`). That often comes from a join that found no match, and then it is one problem and not five.

`Outliers` and `OutOfRange` also find a sign too many, such as an age of -34, where no other value is below 0 or near it.

`LabelLeakage` looks at dates and at gaps too. A column that is only filled in after the outcome, such as the day of a cancellation, gives the label away. A text is judged by numbers that describe it, such as its length. When at least 8 rows have the same text, it is also judged by which text it is.

`MixedTypes` finds amounts with signs as well, such as $1,234.50, 12% or 1.234,50 €. Read as text, each of them is a category of its own. The code makes numbers of them, unless only some have a %, there are several currencies, or it isn't clear what a comma stands for.

With more than 10 classes, `ClassBalance` warns below half of an equal share. For 50 classes, that is 1%. It goes by shares alone. Whether a class has enough rows to learn from is another question, and `smallest_count` tells how many the rarest one has.

`ConflictingLabels` compares rows that have a label. With stored predictions, it also tells how many of them got another one than an equal row, among those that have a prediction.

`Outliers` counts a value as far beyond the rest in two cases. Nothing in the tail of the column leads there, such as to a single age of 999. Or up to 10% of the values lie five times as far from the middle as all others, such as 3% of the amounts in cents, or 99 for "not asked".

`DuplicateColumns` counts copies in `duplicate_columns`: the same values, however they are stored, such as 1 and 1.0. Only those warn, and only those get code that drops them. Columns that group the rows alike, such as a city and its code, are in `equivalent_columns`, and near copies in `almost_duplicate_columns`. Look at what those mean before you drop one.

`FilledGaps` only judges columns with at least 100 values, 50 of them different, and says which ones it left out. One value has to be in 1% of the values that are there, and eight times as common as the next one. Zero, the lowest and the highest value can be real for many rows, such as an income of 0. When one of them stands out, the summary names it, and `common_columns` counts these columns, but the check doesn't warn. `ValueSpikes` finds them when they are new.

`RepeatedIds` needs to know the ID: `vm.Dataset(df, index="order_id")`. With a date column, only rows with the same ID and the same date count, because a customer can come back. When a date is missing, nobody can tell, and the check warns about that too. When an ID has several rows in more than 30% of the table, it is meant to, and nothing is judged. For a key that has to be unique, whatever the date: `vm.RepeatedIds(strict=True)`. It fails for any repeated or missing ID. There is code to remove rows only when they are equal to the earlier one in every column.

`BrokenRules` finds the rules by itself: one number is the sum or the product of two others, or one date is never before another one. At least 80% of the rows have to follow a rule of numbers, and 90% one of dates. When no columns follow such a rule, nothing was tested, so the result is for information and no pass. It looks at the first 100 columns of numbers and says which ones it left out. A rule that you know is safer in `RowRules`.

`DateGaps` counts a stretch without rows when it is three times as long as nearly all others, and longer than chance leaves between random dates. So weekends and quiet tables are no problem. When you know how often a row has to come, say it: `vm.DateGaps(every="1D")`. Then every pause of more than one and a half times that counts, and the check tells how long the longest one is. Days are those of the time zone of your dates.

`DateGaps` also finds dates that were read with day and month in the wrong order. Such a mix-up is impossible after the 12th of a month, so those dates tell which time the data are from. The check warns when at least 10% of the others lie outside that time, and nearly all of them would lie inside it the other way round. With data from a whole year or more nobody can tell, because both ways lie inside.

`FutureDates` only warns about a few dates in a column about the past (`odd_future_dates`). When more than 5% lie in the future, or when dates run on across today, such as the end of a contract, they are taken as planned, and the summary says so. `future_dates` counts all of them. So for a column that can't have any: `vm.FutureDates().only("birth").expect("future_dates", vm.eq(0))`.

### Split

| Check | Question | Default limits |
|---|---|---|
| `SampleSize` | Is there enough data on both sides to trust the results? | Rows: warns below 100; Rows in the reference: warns below 100; Size relative to the reference: warns below 1% |
| `RowOverlap` | Do rows from the current data also appear in the reference? | Share of current rows also in the reference: warns if it is not 0%, fails above 5%; Share of current rows nearly equal to one there, beyond chance: warns above 1% |
| `IndexOverlap` | Do the same IDs appear on both sides? | Share of current IDs also in the reference: warns if it is not 0%, fails above 1% |
| `DateOverlap` | Does the current data start after the reference ends? | Share of current rows from before the reference ends: warns if it is not 0% |

Rows are nearly equal when no number is off by more than a thousandth of its spread, such as after rounding, no date by more than a second, and all else is the same. That needs two columns with more than 50 different numbers, and more such rows than chance explains. Two columns that say the same, such as centimetres and inches, count as one for that. Two cases can really be that much alike, so there is no code to remove them. There is none for equal rows either when chance explains them.

### Drift

| Check | Question | Default limits |
|---|---|---|
| `SchemaMatch` | Does the current data have the columns and types the reference had? | Missing columns: fails if it is not 0; Columns with a changed type: warns if it is not 0; IDs or codes that are written in another way: warns if it is not 0; Unexpected columns: warns if it is not 0 |
| `FeatureDrift` | Which features no longer look like the reference? | Drifted features: warns if it is not 0; Share of drifted features: fails at or above 30%. In a `Monitor`, it is the share of what the model relies on, and a feature only drifted when it moved more than in a [normal week](PRODUCTION.md#save-the-reference) |
| `MultivariateDrift` | Can a model tell the two datasets apart, even when single features look fine? | Separation score (AUC): warns at or above 0.600, fails at or above 0.750 |
| `NewMissingValues` | Do any columns have more missing values than before? | Biggest rise in missing values: warns above 0.5%, fails above 10% |
| `CorrelationChange` | Do features still move together the way they did? | Changed correlations: warns if it is not 0 |
| `NewCategories` | Does the current data contain categories the reference never had? | Highest share beyond what rare values explain: warns if it is not 0%, fails above 5% |
| `OutOfRange` | Do numbers fall outside the range the reference had? | Values far outside the known range: warns if it is not 0; Highest share of values outside, beyond chance: warns above 0.5%, fails above 10% |
| `ValueSpikes` | Does one number come up far more often than before? | Columns with a suddenly common value: warns if it is not 0 |
| `LabelDrift` | Has the thing you predict changed? | Drift strength: warns at or above 1, fails at or above 2; Largest change of one class, as a factor: warns at or above 2 |
| `NewLabels` | Are there classes the reference never had? | Share of rows with a new class: warns if it is not 0%, fails above 0.5% |
| `PowerChange` | Does each feature tell as much about the label as it did before? | Largest change in single-feature power: warns at or above 20%; Features whose link with the label turned around: warns if it is not 0 |
| `PredictionDrift` | Is the model answering differently from before? | Drift strength: warns at or above 1, fails at or above 2; Largest change of one class, as a factor: warns at or above 2; Share of rows with a prediction, on both sides: warns below 95% |
| `StatisticsChange` | How far did the average and the spread of each number move? | For information |

`ValueSpikes` finds a sensor that got stuck, a default for unknown values, or a new limit that cuts off larger ones. A number has to gain two points of the rows and be three times as common as before, or gain 20 points, beyond chance. Up to three in a column can do so. It also has to stand out from the other numbers of the batch. When many rows share a measurement, such as all flights of an hour the temperature, many numbers become more common, and that is no problem. The check looks at columns with more than 50 different numbers. In the others, `FeatureDrift` sees it.

`StatisticsChange` measures how far an average moved in spreads of the reference (`mean_shift`). A column that was constant there has no spread. When it moves, the report shows both averages, and `mean_shift` has no value.

### Model

| Check | Question | Default limits |
|---|---|---|
| `MissingPredictions` | Does every row have a prediction? | Share of rows without a prediction: warns if it is not 0%, fails above 5%; Rows with a prediction that looks like a gap: warns if it is not 0; Share of rows with a prediction but no probability: warns if it is not 0%; Rows with a label that is no finite number: warns if it is not 0; Rows with a class that their probability speaks against: warns if it is not 0 |
| `ClassificationQuality` | How good are the predictions, and do they hold up against the reference? | F1 (macro) and ROC AUC: warn 5% worse than the reference, fail 15% worse than the reference; Share of labelled rows with a prediction, on both sides: warns below 95% |
| `RegressionQuality` | How good are the predictions, and do they hold up against the reference? | RMSE and mean absolute error: warn 10% worse than the reference, fail 30% worse than the reference; Share of labelled rows with a prediction, on both sides: warns below 95% |
| `BaselineComparison` | Does the model beat something trivial? | Certainty that your model is better: warns below 90%, fails below 10% |
| `QualityOverTime` | Does quality hold up from the first rows to the last? | Fitted loss of quality, relative to the average: warns at or above 10%, fails at or above 25%; Share of labelled rows with a prediction: warns below 95% |
| `WeakSegments` | Where does the model fail more than its average suggests? | Weakest segment relative to the average: warns below 80%, and for errors in numbers below 60%; Share of labelled rows with a prediction: warns below 95% |
| `SegmentHeatmap` | How does quality vary across two features at once? | For information |
| `ConfusionMatrix` | Which classes get mistaken for which? | For information. You can set a limit on `worst_recall` |
| `ThresholdExplorer` | What do you gain and lose by moving the decision threshold? | For information |
| `GainsCurve` | If you act only on the highest scores, how much do you catch? | For information |
| `Calibration` | When the model says 80%, is it right 80% of the time? | Gap beyond chance: warns at or above 5%; Largest gap of a group, beyond chance: warns at or above 10%, or less when one class is rare; Share of labelled rows with a probability, and of those with a most likely class: warn below 95% |
| `RegressionErrors` | Are the errors centred on zero, or does the model lean one way? | Bias relative to typical error, beyond chance: warns at or above 30%; Lean between small and large predictions, beyond chance: warns at or above 30% |
| `FeatureImportance` | Which features does the model actually rely on? | For information |
| `TrainingCurve` | Did the boosted model keep training after it stopped improving? | Quality lost by training past the best round: warns at or above 5% |
| `PredictionSpeed` | How long does the model take to answer? | For information |
| `ModelInfo` | Which model is this, exactly? | For information |

These limits compare with the reference, with a simple model or with chance. Whether a score is good enough for you is something that only you can say, such as `suite["ClassificationQuality"].expect("f1", vm.gte(0.8))`. Without a reference and without a limit of yours, the scores are for information, and the report says so.

A forest or a boosted model is often nearly perfect on the rows it learned from. Next to those, any score on new rows looks like a drop. So when quality falls far enough to fail, `ClassificationQuality` and `RegressionQuality` train two small trees, each on one half of the reference. When they find the current rows no harder than the half that they didn't see, for amounts by the mean absolute error, and your model still beats both, the data didn't change and the model isn't broken: it knows the reference by heart. Then the check warns, says so, and doesn't fail. `PredictionDrift` does the same when the answers of those trees didn't move either. Whether the model really learned from the reference is only a guess. You know it, so say it: `vm.Dataset(df, trained_on=False)` for rows that it never saw. Then the check fails as it should, and with `trained_on=True`, or without an answer, it only warns. Such a warning never looks like any other: `result.original_status` is "fail", the limit reads "Fails below 0.72, but only warns here", and the summary says why. `BaselineComparison` does the same when it gives way. A limit that you set with `expect()` never does. The better comparison is a reference that the model never saw. With fewer than 100 rows in the reference, or without features, nobody can tell, and the check fails as usual.

The order of the probabilities can get lost while the classes stay as good as they were, so `ClassificationQuality` compares the ROC AUC too, when the reference has probabilities. And a few huge errors can hide that all others got larger, so `RegressionQuality` compares the mean absolute error beside the RMSE. A limit of your own on `f1` or `rmse` takes the place of the one on that score, and the other score is still compared. To judge by your limits alone, use `.without_defaults()`.

`WeakSegments` expects larger errors on larger amounts. So expensive houses are only a weak spot when the model is worse there than their price explains. That goes for amounts that are never below 0, and not with a cost function of yours.

`BaselineComparison` fails when the model is probably no better than the simple one: it wins on fewer than 10% of the resampled tables. To be exactly as good as the small tree counts as half a win. To be as good as a constant answer counts as none. There are two cases where it only warns:

- **The model is less than 5% behind the small tree**, and surely better than a constant answer. A small tree knows all there is about simple data, and a larger model learns a little noise too.
- **Its probabilities put the rows in a better order** than those of the tree, which `roc_auc`, `tree_roc_auc` and `order_certainty` tell. Of a rare class, hardly any row reaches a probability of 50%. Then the classes look useless, and what the model needs is another threshold.

F1, precision and recall are averages over every class that occurs in the labels or the predictions, as in scikit-learn. A class that the model never learned counts as 0, and the report says how many rows have it.

ROC AUC, log loss, the Brier score and calibration use the rows with probabilities. A class that the model never learned had the probability 0. So its rows count as "not this class" for the others, and they make the log loss a lot worse. With three or more classes, the Brier score adds up the squared gaps of all classes, as in scikit-learn. With two, it is that of the positive class. A batch with a single class has a log loss, but no ROC AUC.

`Calibration` looks at the probability of the positive class of two, and at that of the most likely one of three or more. Of two classes, the probability of one is what the other leaves over. That is no longer so when a row can be of a class that the model never learned. Then both are looked at, and the one that is further off counts.

With three or more classes, a row with the same probability for all of them has no most likely class. `Calibration` leaves it out of the gap, tells how many there are (`undecided_rows`), and warns when fewer than 95% of the rows have a most likely class (`decided_share`). When none has, it gives no verdict. The Brier score still counts all rows. Where some of the classes share the first place, each of them counts for its part. So the result never depends on the order or the names of the classes.

A model can be right on average and still say too little for one group and too much for another. So with two classes and at least 200 rows, `Calibration` also searches for groups of rows whose probabilities are off in one direction. It finds them on one half of the rows and measures them on the other, and then the other way round. `group_gap` is the largest gap as measured, and `excess_group_gap` is what is left of it after chance. The limit is 10 points. When the rarer class has fewer than 10% of the rows, it is that share, but at least 3 points.

`ThresholdExplorer` looks for the best F1 among all probabilities that occur. Its slider has the threshold that gives it, and yours, besides every hundredth. With more than 15 classes, `ConfusionMatrix` shows the 15 most common ones, and all other predictions in one last column.

The mean absolute percentage error leaves out rows whose true value is 0, because nothing is a percentage of that. The report says how many, and `mape_coverage` is the share of rows that are left. Once you set a limit on `mape`, the check warns about any such row, also in the reference when your limit compares with it. A limit of yours on `mape_coverage` takes the place of that warning.

`ModelInfo` hides settings that look like a password, a key or a token, and writes `(hidden)` in their place. Of an object inside a setting, such as another model or a table, it only shows the type. It goes by names and by common forms of keys, so look at the page before you share it when a model holds secrets under other names.

`RegressionErrors` compares the average error with the typical one. `relative_bias` is that share as it was measured. `confirmed_relative_bias` is the same, but 0 as long as chance could explain it, and the default limit is on this one. It goes when you set a limit on `relative_bias`. `bias_p_value` is the chance of such an error without a real lean, and `lean_is_real` is its older name. With a single row, these three have no value, because one error doesn't tell how much errors vary.

`RegressionErrors` also compares small predictions with large ones. A model that plays safe is too high for the small amounts and too low for the large ones, and its average error hides that. `lean_by_size` puts the predictions into ten groups by size. It is how far the average errors of these groups are apart, as a share of the typical error, and 0 as long as chance could explain it.

`RegressionQuality` also gives `wape`: all errors together as a share of all amounts together. Unlike `mape`, it has a value when some amounts are 0, and small amounts don't dominate it. It has no limit of its own. To set one: `.expect("wape", vm.lt(0.2))`.

### Batch

These look at a batch as a whole, and at the batches before it. Only `monitoring_suite()` has them, and [`Monitor`](PRODUCTION.md#check-every-batch) tells them what is known about earlier ones.

| Check | Question | Default limits |
|---|---|---|
| `BatchSize` | Is this batch as big as the ones before? | Size compared with the usual batch: warns below 50% or above 200%, fails below 20%. Sizes that came before are fine. An empty batch fails. With fewer than three earlier batches, it warns below 100 rows |
| `BatchDates` | Does this batch go on where the last one ended? | Time since the last batch: warns above 1.5 periods, and fails when nothing is new; Age of the newest row: warns above 1 period, fails above 2; Future-dated rows: warns if it is not 0 |

A row is dated in the future when that is more than a day after now. With `every`, it is more than a day after the period that the batch is for. That day is there because clocks differ, and because a date without a time zone can be from anywhere. When batches come more often than once a day, and all dates tell their time zone, one period takes its place. A row from the future doesn't count as the newest one. When a batch has no other dates, `BatchDates` fails.

### Checks that need settings

No suite includes these, because they need something from you.

| Check | What it does |
|---|---|
| `RowRules({"age": [rules.in_range(0, 120)]})` | Tests every row against rules for ranges, lists, patterns, words, JSON, SQL, Python and your own functions |
| `GroupFairness("region", control="plan")` | Compares quality between groups: warns when one is 10% below the average, and fails at 20%. Also warns when fewer than 95% of the labelled rows have a prediction. With two classes and no `control`, it also warns when the recall of the positive class differs by 20 points or more, beyond chance (`confirmed_recall_gap`). Your own limit on `recall_gap` takes the place of that one. How often each group gets the positive class has no limit until you set one on `selection_gap` |
| `ModelComparison({"old": a, "new": b})` | Ranks models and says how sure the lead is |
| `GroupBy(FeatureDrift(), "country")` | Runs any check once per value of a column |
| `MultilabelQuality("labels", "predicted_labels")` | Several labels per row. Warns when fewer than 95% of the labelled rows have a prediction |

## What a pass covers

These checks go through several things, and can't always check all of them. The result says what was left out and why, `result.left_out` has the whole list, and the metric `coverage` is the share that was checked. To insist on all of it, set a limit: `.expect("coverage", vm.eq(1))`. When nothing is left to check, the check is skipped.

| Check | Goes through | Leaves out |
|---|---|---|
| `FeatureDrift` | features | dates, columns of numbers without a value on one side, and columns with too few rows to tell |
| `NewCategories` | category features | columns without a value in the current data |
| `OutOfRange` | number features | the same, and columns with fewer than 20 values in the reference |
| `PowerChange` | features | columns without a value on one side |
| `FilledGaps` | features with numbers | columns with fewer than 100 values, or fewer than 50 different ones |
| `BrokenRules` | columns of numbers or dates | columns of numbers with fewer than 100 values or up to 5 different ones, and all beyond the first 100 |
| `ValueSpikes` | features with numbers | columns with up to 50 different numbers in the reference, and those with fewer than 50 values on one side |
| `CorrelatedFeatures` | pairs of features | all beyond the first 60 columns (`max_columns`), and pairs with fewer than 20 rows that have both |
| `CorrelationChange` | pairs of features | the same with 40 columns, and columns that hardly vary on one side |
| `HiddenMissing` | columns | those where 'none', 'missing' or -1 is so common that it can be a category |
| `SpellingVariants` | category columns | columns with more than 5,000 different values |
| `Outliers` | columns of numbers or dates | columns with fewer than 20 values |
| `QualityOverTime` | periods from the first label to the last | periods where fewer than 20 rows (`min_rows`) have a label and a prediction. They have no point in the chart, and their rows still count for the trend. Also the time before the first label and after the last one, when enough rows are from then |
| `GroupFairness` | groups | groups where fewer than 30 rows (`min_rows`) have a label and a prediction, and those without another one to compare with. The rows of a small group still count for the average |
| `ModelComparison` | models | models without a prediction for some of the rows, or whose score is no finite number |
| `GroupBy` | groups | groups with fewer than 50 rows (`min_rows`), all but the 12 largest (`max_groups`), those that only one side has, and those that the check itself could not judge. `rows_checked` is the share of rows in the others |
| `RowRules` | rules | rules for a column without any value |

Rows without a label or a prediction don't count for a score. `ClassificationQuality`, `RegressionQuality`, `MultilabelQuality`, `GroupFairness`, `WeakSegments`, `SegmentHeatmap`, `QualityOverTime`, `BaselineComparison`, `RegressionErrors` and `ConfusionMatrix` tell how many rows stand behind theirs, under the same names:

- `total_rows`, `evaluated_rows` and `excluded_rows`: all rows, those that were scored, and those that were left out.
- `label_coverage`: the share of all rows that have a label.
- `prediction_coverage` and `missing_predictions`: of the rows with a label, the share that has a prediction, and how many have none.
- `proba_coverage` and `missing_probas`: the same for probabilities, in `ClassificationQuality`, `Calibration`, `ThresholdExplorer` and `GainsCurve`. The last three only score rows with a probability, so these are their `evaluated_rows`.
- `scorer_coverage` and `missing_for_scorers` in `ClassificationQuality`: the same for the rows that your own metrics get. Where there are probabilities, those are the rows with both.
- `charted_rows` in `QualityOverTime` and `compared_rows` in `GroupFairness`: the rows in the periods and groups that were not left out.

`ClassificationQuality`, `RegressionQuality` and `MultilabelQuality` tell the same about the reference, with `reference_` in front: `reference_evaluated_rows`, `reference_prediction_coverage` and so on. `PredictionDrift` needs no label, so there `prediction_coverage` is a share of all rows, on both sides.

`MissingPredictions` is the check that judges them. But a score that passes has to mean something by itself too. So all of these also warn when fewer than 95% of the labelled rows are behind a score that they judge, by a limit of yours or their own. `ConfusionMatrix` only judges when you set a limit. A limit that compares with the reference needs 95% of the rows there too, and one like `vm.gte(0.8)` holds without them. `PredictionDrift` warns when fewer than 95% of the rows on one side have a prediction. You can move these limits like any other: `.expect("proba_coverage", vm.gte(0.8))`.

A row with the same probability for each of three or more classes has no prediction either, unless you gave one (`undecided_rows`). With probabilities, `MissingPredictions` also counts rows whose class can't come from them (`contradicting_rows`), such as a "no" beside 97%. Then one of the two is from another row or another model. You don't have to name your threshold: of two classes, the one that explains most rows is taken. With more, the most likely class is expected. A difference of up to 10 points is no problem, such as after rounding.

A pass also needs enough rows. `ClassificationQuality`, `RegressionQuality`, `MultilabelQuality` and `PowerChange` say so when they had too few: when twice the change that their limit allows could still be chance. `Calibration` does when chance alone makes a gap as large as its limit. `result.weak` has the reason. It is a rule of thumb, and no promise about other passes.

`WeakSegments` ranks all features, and then searches in the 6 that errors depend on most (`max_features`). Like `UnlabelledSegments`, it only names a group that chance doesn't explain, so it can miss a small one. Both find groups on one half of the rows and measure them on the other. Then the halves change places, so that it hardly depends on how the rows were dealt out whether a group is found. A group inside a wider one is only named when it is clearly worse than the wider one.

## Checks that know the rows

These checks tell which rows of the current data are behind what they found. `report["DuplicateRows"].rows` is True for each of them, and the report shows a few.

`MissingValues`, `HiddenMissing`, `FilledGaps`, `DuplicateRows`, `RepeatedIds`, `ConflictingLabels`, `MixedTypes`, `SpellingVariants`, `JunkText`, `BrokenText`, `StringLengths`, `Outliers`, `UnusualRows`, `BrokenRules`, `FutureDates`, `UnlabelledSegments`, `RowOverlap`, `IndexOverlap`, `DateOverlap`, `NewMissingValues`, `NewCategories`, `OutOfRange`, `ValueSpikes`, `NewLabels`, `MissingPredictions`, `ClassificationQuality`, `WeakSegments`, `RowRules` and `MultilabelQuality`.

`GroupBy` has the rows of the check that it repeats.

## All plots

A report lists all of its plots under *Plots*. Each column also has its distribution, the label by its values, and its path over time, under *Features*.

| Plot | Check |
|---|---|
| Correlation matrix. Pick a cell to see its two features against each other: as dots, box plots or shares | `CorrelatedFeatures` |
| Missing share by column, and which columns are missing together | `MissingValues` |
| Share of rows with a disguised gap | `HiddenMissing` |
| Values of a column where one stands out | `FilledGaps` |
| Letters in each value of a text column | `StringLengths` |
| Unusual rows among the others, one dot per row | `UnusualRows` |
| A total against its parts, one dot per row | `BrokenRules` |
| Rows per hour, day, week or month | `DateGaps`, `DateOverlap` |
| How often rows repeat | `DuplicateRows` |
| Share of extreme values by column | `Outliers` |
| Share of rows by class | `ClassBalance` |
| Labels found on conflicting rows | `ConflictingLabels` |
| Unlabelled share by group | `UnlabelledSegments` |
| Predictive power of each feature alone, and of IDs, dates and position | `LabelLeakage`, `IdentifierLeakage` |
| Distributions before and now, for each feature, the label and the prediction | `FeatureDrift`, `LabelDrift`, `PredictionDrift` |
| Matrix of the correlations that changed, with both datasets for the cell you pick | `CorrelationChange` |
| Features that tell the datasets apart | `MultivariateDrift` |
| Missing share and predictive power, before and now | `NewMissingValues`, `PowerChange` |
| Share of values outside the known range | `OutOfRange` |
| Share of rows with a new category | `NewCategories` |
| Share of rows with a suddenly common value, before and now | `ValueSpikes` |
| How far averages moved | `StatisticsChange` |
| How many rows are behind the scores | `MissingPredictions` |
| F1, precision and recall by class | `ClassificationQuality` |
| ROC curve and precision-recall curve, for each class | `ClassificationQuality` |
| Predicted probability by true class | `ThresholdExplorer`, and `ClassificationQuality` with three or more classes |
| Confusion matrix, for both datasets | `ConfusionMatrix` |
| Precision and recall by threshold, with a slider | `ThresholdExplorer` |
| Gains curve, and the share of positives in each tenth of the rows | `GainsCurve` |
| Calibration curve, how often each probability comes up, and groups where it is off | `Calibration` |
| Predicted against actual, one dot per row | `RegressionQuality` |
| Distribution of the errors, and the average error from small to large predictions | `RegressionErrors` |
| Quality over time, and predicted and actual numbers over time | `QualityOverTime` |
| Quality by segment, and a heatmap around each weak one | `WeakSegments` |
| Quality across two features as a heatmap | `SegmentHeatmap` |
| Your model against simple ones | `BaselineComparison` |
| Feature importance | `FeatureImportance` |
| Training curve of a boosted model | `TrainingCurve` |
| Quality by group, models compared, values that follow each rule, F1 by label | `GroupFairness`, `ModelComparison`, `RowRules`, `MultilabelQuality` |

## The three packages side by side

What each package calls its check. *Old* means Evidently's older tests and metrics, which its current version keeps under `evidently.legacy`. A dash means that I found none.

### Data quality, side by side

| What it checks | Deepchecks | Evidently | validmetrics |
|---|---|---|---|
| What is in each column | ColumnsInfo | MeanValue, MinValue, RowCount and 7 more | ColumnProfile |
| Missing values | PercentOfNulls | MissingValueCount, EmptyRowsCount and 2 more | `MissingValues` |
| Hidden gaps, such as 'N/A' | MixedNulls | TestNumberOfDifferentMissingValues (old) | `HiddenMissing` |
| Gaps filled with one value | – | – | `FilledGaps` |
| Repeated rows | DataDuplicates | DuplicatedRowCount | `DuplicateRows` |
| Repeated IDs | – | TestColumnAllUniqueValues (old) | `RepeatedIds` |
| Repeated columns | – | DuplicatedColumnsCount, AlmostDuplicatedColumnsCount | `DuplicateColumns` |
| Same input, different label | ConflictingLabels | TestConflictTarget, TestConflictPrediction (old) | `ConflictingLabels` |
| Columns with one value | IsSingleValue | ConstantColumnsCount, AlmostConstantColumnsCount | `ConstantColumns` |
| Numbers mixed with words, or stored as text in some rows | MixedDataTypes | – | `MixedTypes` |
| One category, several spellings | StringMismatch | – | `SpellingVariants` |
| Values made only of symbols | SpecialCharacters | – | `JunkText` |
| Broken characters | – | – | `BrokenText` |
| Odd text lengths | StringLengthOutOfBounds | – | `StringLengths` |
| Extreme or absurd values | – | – | `Outliers` |
| Unusual rows | OutlierSampleDetection | – | `UnusualRows` |
| Totals and dates that don't fit together | – | – | `BrokenRules` |
| Days or weeks without rows | – | – | `DateGaps` |
| Dates in the future | – | – | `FutureDates` |
| Rare classes | ClassImbalance | ClassificationClassBalance (old) | `ClassBalance` |
| Labels missing more in some groups | – | – | `UnlabelledSegments` |
| Correlated features | FeatureFeatureCorrelation | CorrelationMatrix, DatasetCorrelations and 2 more | `CorrelatedFeatures` |
| A feature that gives the label away | FeatureLabelCorrelation | TestTargetFeaturesCorrelations (old) | `LabelLeakage` |
| An ID or date that predicts the label | IdentifierLabelCorrelation | – | `IdentifierLeakage` |

### Split, side by side

| What it checks | Deepchecks | Evidently | validmetrics |
|---|---|---|---|
| Enough rows on both sides | DatasetsSizeComparison | TestNumberOfRows (old) | `SampleSize` |
| Same rows on both sides | TrainTestSamplesMix | – | `RowOverlap` |
| Same IDs on both sides | IndexTrainTestLeakage | – | `IndexOverlap` |
| Dates that overlap | DateTrainTestLeakageDuplicates, DateTrainTestLeakageOverlap | – | `DateOverlap` |

### Drift, side by side

| What it checks | Deepchecks | Evidently | validmetrics |
|---|---|---|---|
| Columns or types that changed | – | TestColumnsType, TestNumberOfColumns (old) | `SchemaMatch` |
| Drift of each feature | FeatureDrift | ValueDrift, DriftedColumnsCount | `FeatureDrift` |
| Drift of all features together | MultivariateDrift | – | `MultivariateDrift` |
| More missing values than before | – | MissingValueCount | `NewMissingValues` |
| Correlations that changed | – | TestCorrelationChanges (old) | `CorrelationChange` |
| New categories | NewCategoryTrainTest, StringMismatchComparison | TestCatColumnsOutOfListValues (old) | `NewCategories` |
| Numbers outside the known range | – | TestNumColumnsOutOfRangeValues (old) | `OutOfRange` |
| One value that became common | – | TestMostCommonValueShare (old) | `ValueSpikes` |
| Drift of the label | LabelDrift | ValueDrift | `LabelDrift` |
| New classes in the label | NewLabelTrainTest | TestValueList (old) | `NewLabels` |
| Features that predict the label differently | FeatureLabelCorrelationChange | TestTargetFeaturesCorrelations (old) | `PowerChange` |
| Drift of the predictions | PredictionDrift | ValueDrift | `PredictionDrift` |
| Averages that moved | – | MeanValue | `StatisticsChange` |

### Model, side by side

| What it checks | Deepchecks | Evidently | validmetrics |
|---|---|---|---|
| Rows without a prediction | – | MissingValueCount | `MissingPredictions` |
| Scores for classes | SingleDatasetPerformance, TrainTestPerformance, RocReport | Accuracy, F1Score, RocAuc and 11 more | `ClassificationQuality` |
| Scores for numbers | SingleDatasetPerformance, TrainTestPerformance | MAE, RMSE, R2Score and 3 more | `RegressionQuality` |
| Better than a simple model? | SimpleModelComparison | DummyAccuracy, DummyMAE and 11 more | `BaselineComparison` |
| Quality from first to last rows | – | RegressionPreset | `QualityOverTime` |
| Groups where the model is weak | WeakSegmentsPerformance | ClassificationQualityByFeatureTable, RegressionErrorBiasTable (old) | `WeakSegments` |
| Quality across two features | SegmentPerformance | – | `SegmentHeatmap` |
| Confusion matrix | ConfusionMatrixReport | ClassificationPreset | `ConfusionMatrix` |
| Moving the decision threshold | – | ClassificationPreset | `ThresholdExplorer` |
| Gains and lift | – | ClassificationLiftCurve, ClassificationLiftTable (old) | `GainsCurve` |
| Calibration | CalibrationScore | – | `Calibration` |
| Errors that lean one way | RegressionErrorDistribution, RegressionSystematicError | MeanError | `RegressionErrors` |
| Features the model relies on | UnusedFeatures | DataDriftTable (old) | `FeatureImportance` |
| Boosting trained too long | BoostingOverfit | – | `TrainingCurve` |
| Prediction speed | ModelInferenceTime | – | `PredictionSpeed` |
| Type and settings of the model | ModelInfo | – | `ModelInfo` |

### Checks you set up yourself, side by side

| What it checks | Deepchecks | Evidently | validmetrics |
|---|---|---|---|
| Your own rules for values | – | InRangeValueCount, InListValueCount and 4 more | `RowRules` |
| Fairness between groups | PerformanceBias | – | `GroupFairness` |
| Several models compared | MultiModelPerformanceReport | – | `ModelComparison` |
| Any check, once per group | – | GroupBy | `GroupBy` |
| Several labels per row | – | – | `MultilabelQuality` |

## Where each Deepchecks check went

Its checks for tables, with the old names it still accepts.

| Deepchecks | Here |
|---|---|
| ClassImbalance | `ClassBalance` |
| ColumnsInfo | `ColumnProfile` |
| ConflictingLabels | `ConflictingLabels` |
| DataDuplicates | `DuplicateRows` |
| FeatureFeatureCorrelation | `CorrelatedFeatures` |
| FeatureLabelCorrelation | `LabelLeakage` |
| FeatureLabelCorrelationChange | `PowerChange` |
| IdentifierLabelCorrelation | `IdentifierLeakage` |
| IsSingleValue | `ConstantColumns` |
| MixedDataTypes | `MixedTypes` |
| MixedNulls | `HiddenMissing` |
| PercentOfNulls | `MissingValues` |
| OutlierSampleDetection | `UnusualRows`, and `Outliers` for a few absurd values |
| SpecialCharacters | `JunkText`, `BrokenText` |
| StringLengthOutOfBounds | `StringLengths` |
| StringMismatch | `SpellingVariants` |
| StringMismatchComparison | `NewCategories` |
| DatasetsSizeComparison | `SampleSize` |
| DateTrainTestLeakageDuplicates, DateTrainTestLeakageOverlap | `DateOverlap` |
| IndexTrainTestLeakage | `IndexOverlap` |
| TrainTestSamplesMix | `RowOverlap` |
| CategoryMismatchTrainTest, NewCategoryTrainTest | `NewCategories` |
| NewLabelTrainTest | `NewLabels` |
| FeatureDrift, TrainTestFeatureDrift | `FeatureDrift` |
| LabelDrift, TrainTestLabelDrift | `LabelDrift` |
| PredictionDrift, TrainTestPredictionDrift | `PredictionDrift` |
| MultivariateDrift, WholeDatasetDrift | `MultivariateDrift` |
| SingleDatasetPerformance, TrainTestPerformance | `ClassificationQuality`, `RegressionQuality` |
| ConfusionMatrixReport | `ConfusionMatrix` |
| RocReport | `ClassificationQuality` |
| CalibrationScore | `Calibration` |
| SimpleModelComparison | `BaselineComparison` |
| MultiModelPerformanceReport | `ModelComparison` |
| WeakSegmentsPerformance | `WeakSegments` |
| SegmentPerformance | `SegmentHeatmap` |
| PerformanceBias | `GroupFairness` |
| RegressionErrorDistribution, RegressionSystematicError | `RegressionErrors` |
| UnusedFeatures | `FeatureImportance` |
| BoostingOverfit | `TrainingCurve` |
| ModelInferenceTime, ModelInfo | `PredictionSpeed`, `ModelInfo` |

## Where each Evidently metric went

Its metrics for tables, and its tests for strings.

| Evidently | Here |
|---|---|
| RowCount, ColumnCount, DatasetStats, DataSummaryPreset, ValueStats | `ColumnProfile` |
| MinValue, MaxValue, MeanValue, MedianValue, StdValue, SumValue, QuantileValue, UniqueValueCount | `ColumnProfile`, as metrics such as `mean.price` or `q95.price`, and `StatisticsChange` to compare with the reference |
| MissingValueCount, DatasetMissingValueCount, EmptyRowsCount, EmptyColumnsCount | `MissingValues`, and `NewMissingValues` to compare with the reference |
| ConstantColumnsCount, AlmostConstantColumnsCount | `ConstantColumns` |
| DuplicatedRowCount, DuplicatedColumnsCount, AlmostDuplicatedColumnsCount | `DuplicateRows`, `DuplicateColumns` |
| InRangeValueCount, OutRangeValueCount, InListValueCount, OutListValueCount, CategoryCount, ColumnTest, RowTestSummary | `RowRules`, and `OutOfRange` or `NewCategories` to compare with the reference |
| CorrelationMatrix, ColumnCorrelationMatrix, ColumnCorrelations, DatasetCorrelations, ColumnInteractionPlot | `CorrelatedFeatures`, `CorrelationChange` |
| ValueDrift, DriftedColumnsCount, DataDriftPreset | `FeatureDrift` |
| ClassificationPreset, Accuracy, Precision, Recall, F1Score, RocAuc, LogLoss, TPR, TNR, FPR, FNR, and the ByLabel versions | `ClassificationQuality` |
| RegressionPreset, MAE, RMSE, MAPE, R2Score, MeanError, AbsMaxError | `RegressionQuality` |
| All Dummy metrics and presets | `BaselineComparison`, as metrics such as `constant.accuracy` |
| ROC and PR curves, PR table, probability distribution, class separation | `ClassificationQuality`, `ThresholdExplorer` |
| Lift curve, lift table | `GainsCurve` |
| Quality by feature, error bias table | `WeakSegments`, `SegmentHeatmap`, `RegressionErrors` |
| Error distribution, error normality, top errors | `RegressionErrors` |
| Predicted against actual, errors over time | `RegressionQuality`, `QualityOverTime` |
| Conflicting target, conflicting prediction | `ConflictingLabels` |
| Target by feature, values over time | Each feature in the report |
| Mean within a number of standard deviations | `StatisticsChange`, as `mean_shift.price` |
| GroupBy | `GroupBy` |
| Contains, DoesNotContain, IncludesWords, ExcludesWords, BeginsWith, EndsWith, RegExp, ExactMatch, ItemMatch, ItemNoMatch, WordMatch, WordNoMatch, ContainsLink, TriggerWordsPresent | `rules` |
| IsValidJSON, JSONMatch, JSONSchemaMatch, IsValidPython, IsValidSQL | `rules` |
| TextLength, WordCount, SentenceCount, NonLetterCharacterPercentage | Worked out for every column of free text |
| Drift methods: Anderson-Darling, chi-squared, Cramér-von Mises, energy, Fisher, G, Hellinger, Jensen-Shannon, KL, KS, Mann-Whitney, MMD, PSI, t, total variation, Wasserstein, z | `FeatureDrift(method=...)` |
| Guardrails | `rules.broken(value, rules)` |
| The older tests, such as TestColumnValueMean or TestShareOfMissingValues | A limit on the same number, such as `ColumnProfile().expect("mean.price", vm.between(10, 20))` |

## Not covered

- **Text, images and rankings:** the checks for whole texts, pictures and recommendations are taken out for now, together with entity tags, embeddings and a language model as judge. Strings in tables are covered.
- **Evidently's platform:** tracing, prompt management, synthetic data, alerting, user accounts, and Spark.
- **A few older extras of Evidently** that say less than what is here:
  - TestPredictionFeaturesCorrelations and TestTargetPredictionCorrelation: how closely predictions follow each feature, and the label. See `FeatureImportance` and the quality scores.
  - RegressionErrorNormality: a Q-Q plot of the errors. `RegressionErrors` has the heaviness of their tails as a number.
- **The Epps-Singleton drift test.** It can't handle a column of mostly zeros, and with few rows on one side it finds drift in every second column that did not change. Use `method="mmd"`.

## Weaknesses found in the originals

I ran each case below on the published packages, through their public interface, and then on this package. Deepchecks 0.19.1 ran on Python 3.11 with NumPy 1.26 and scikit-learn 1.3. Evidently 0.7.23 ran with pandas 2.

| What was tested | There | Here |
|---|---|---|
| Weak segments when mistakes are purely random (1,000 rows) | Deepchecks warned in 32 of 40 runs, because it finds and measures a segment on the same rows | 2 of 100 |
| Weak segments after dividing the target by 100 | Deepchecks went from 15 of 15 found to 0 of 15, because of a fixed minimum gain | Same result in both units |
| Titles of the largest regression errors | Deepchecks lists the largest *under*-estimates as "Largest over estimation errors" | Named by direction |
| Default drift test, reference of 5,000 rows, unchanged batch of 100 | Evidently flagged 41 of 60, because it picks the method from the reference size alone | 5 of 600 |
| Cramér-von Mises test on whole numbers, 300 unchanged rows against 3,000 | Evidently flagged 200 of 200, because it can't handle equal values | 12 of 200, with a limit of 5% |
| PSI for a real shift, after adding one extreme value | Evidently fell from 0.94 to 0.0003 | 0.85 both times |
| Import with the newest NumPy, pandas, scikit-learn and setuptools (December 2026) | Both failed | Works |
| The condition on rare classes | Deepchecks warned about 500 rows of each class, and passed 20 against 980 | The other way round |
| 5 gaps in a table of 4 rows and 3 columns | Evidently's DatasetMissingValueCount says 125% are missing | 42% |
| DummyMAE of a model that is 50 too high everywhere | Evidently gives the 49.9 of the model itself | 15.9, by always predicting the average |

Some of these may be fixed in later versions.

## How chance is handled

Most false alarms in this kind of tool come from small samples. These rules keep them down:

- **Drift** has to be large enough to matter and larger than chance explains. The same goes for a class that became more or less common.
- **A distance that you name**, such as PSI, also has to be larger than chance explains, unless you give a threshold of your own. In small batches, chance alone moves it beyond the usual one.
- **Wide tables** give no more false alarms than narrow ones, because the evidence that a feature needs grows with their number. Each test can still flag a feature in a table with a thousand of them.
- **A drift test that you name** raises a false alarm as rarely as its limit says, also with a small batch, many equal values, or 40 columns. The package's own tests simulate that for each of them. Welch's t test is the exception: with few rows and a long tail, it is wrong more often.
- **Quality** drops have to exceed both your tolerance and the uncertainty of the score. In a small batch, a rare class can go unnoticed by chance, so that uncertainty also comes from the reference. And a few rows of the reference can all be right by chance, so there it also comes from the batch.
- **Changed correlations and predictive power** have to stand out from chance too. The rows of both datasets are dealt out again at random, 20 times, as many to each side as before. A change only counts when it is far larger than in all of these. With few rows, the power of a feature is the average of several cross-validations. So a batch of 100 rows is not blamed for lacking what only a large table has.
- **Segments** are found on one half of the rows and tested on the other, both ways.
- **New categories** are compared with how often a column with many rare values shows new ones anyway. A new spelling of a known category always counts.
- **Many categories**, such as a column of cities, get a test that stays right when most of them have only a few rows. A small batch never has them all, and that is no drift.
- **Equal rows** are normal in a table with few different values, such as a survey. Limits on duplicate, shared and conflicting rows move up by what you would find with every column shuffled, doubled because real columns depend on each other. Where chance explains some shared rows, `RowOverlap` allows one percentage point more than that.
- **Correlations and leaks through an ID or date** have to be stronger than a column that says nothing would seem with this many rows.
- **New missing values** only count when chance does not explain them.
- **Unusual rows** are compared with the same values in shuffled combinations, so skewed columns and rare categories don't count as unusual.
- **Out-of-range values and separation scores** have limits that depend on the number of rows.
- **Absurd values** always count, even a single age of 999. What is absurd depends on how fast the rest of the column thins out, so the long tail of incomes or prices is not.
- **Calibration** gaps are compared with those that perfect probabilities would show in as many rows.

For the checks and limits that came last, I made 120 tables with nothing wrong in them, with 300 or 3,000 rows and a model for classes or amounts. None of the new checks warned, and no quality check failed. I also ran the new checks on 228 real tables from R packages, each cut in two at random. Four tables got a warning: two for `FilledGaps` and two for `BrokenRules`, such as an age that is not the age at entry plus the time since then. Next to them, I broke tables in 46 ways and compared them with a healthy one, such as gaps filled with the average, three weeks that are missing, or a total that no longer adds up. 44 are found. The other two are categories that changed places without much effect on the model.

A single table on its own tells less. These still go unnoticed there:

- gaps filled with 0, or with the lowest value of a column. `ValueSpikes` finds them next to a reference where they are new.
- days and months that changed places in some rows, as long as the dates stay possible.
- a few postal codes that lost a digit. A rule of your own finds them, in `RowRules`.

On 30 weeks of [real flights](PRODUCTION.md#on-real-data), the new checks on dates, rules, filled gaps and sudden values gave 2 warnings in all, both from `ValueSpikes`.

I tested the full suite on 108 random datasets with nothing wrong in them, from 200 to 5,000 rows: 6 of about 4,900 results were false alarms. Two checks also fired 33 times for a real reason. The test models were weaker near their decision boundary (`WeakSegments`), and some were barely better than a small tree (`BaselineComparison`).

I also cut 264 real tables that come with R packages in two at random, so that nothing can have changed. The checks for drift of features, labels, correlations and predictive power warned on 0 to 2 of them. `PredictionDrift` warned on 19, because those models knew their training half by heart.

For the limits of 0.14.3, I took 226 real tables that come with R packages, trained a forest or a boosted model on each, and compared it with new rows of the same table. Nothing was wrong with these models, and still:

| | Before | Now |
|---|---|---|
| Quality checks that failed, with its training rows as the reference | 103 of 226 | 36 |
| Quality checks that failed, with other rows as the reference | 0 | 0 |
| `PredictionDrift` that failed, with its training rows as the reference | 19 | 6 |
| `BaselineComparison` that failed | 48 | 34 |
| `WeakSegments` that warned, for amounts | 37 of 66 | 22 |
| `Outliers` that warned | 40 of 226 | 18 |

Of the 36, 17 are models that also lose against a small tree. What was broken on purpose is still found. In simulated tables, a feature that turned around, a broken feature and wrong labels still made the quality checks fail in 68 of 70 cases when the reference was new to the model. When the model itself was broken, by swapping 40% of its answers, one failure in six became a warning. With 3% of a column in another unit, `Outliers` found nothing before, and now it finds all of them in columns without a long tail. A segment with twice the usual error still stands out in nine tables of ten or more, one with 1.5 times the usual error mostly doesn't.

Five more limits come from the same tables, and from the prices of 21,613 real houses with things broken on purpose. Four of them are stricter now, because hardly any healthy table comes near them. `UnusualRows` is more patient, because many healthy tables have a few odd rows:

| | Limit before | Limit now | Healthy results above the old one | Above the new one |
|---|---|---|---|---|
| `NewMissingValues`, rise in the worst column | 1% | 0.5% | 0 of 438 | 0 |
| `DuplicateRows` | 1% | 0.5% | 103 of 438 | 116 |
| `OutOfRange` | 1% | 0.5% | 5 of 438 | 7 |
| `RegressionErrors`, bias relative to the typical error | 50% | 30% | 4 of 225 | 11 |
| `UnusualRows`, more than normal | 1% | 1.5% | 25 of 401 | 19 |

Tables with duplicates mostly have real ones, so there the stricter limit finds more. On real house sales, the new bias limit found predictions that were too low by 35% of a typical error. The old one missed them.

Small batches are harder to judge. So I made 200 of each kind, with 100, 200, 500 or 1,000 rows and a class of 2%, 5% or 20%, and compared them with 5,000 rows. First with nothing changed in them, then with one thing changed.

- **Nothing changed.** `CorrelationChange` and `ClassificationQuality` warned on at most 1.5% of the batches of a kind, and `PowerChange` on at most 6% of those that it judged. It skips a batch with fewer than three rows of a class, which were 147 of the 200 with 100 rows and a class of 2%.
- **Something changed.** `CorrelationChange` noticed all of it. The other two need enough rows of the rare class. With a class of 20%, `PowerChange` noticed a feature that lost its power in 65% of the batches of 200 rows and in all of 500. With a class of 5%, that was 31% of 500 rows and 88% of 1,000. A model that guessed in half of the rows stood out in 90% of the batches of 500 rows with a class of 20%, but only in 10% of 1,000 rows with a class of 5%.

So with fewer than about 50 rows of a class, a pass of these two says little. The result says so itself: in the batches where they noticed less than half, every pass came with "A smaller change can go unnoticed", and where they noticed all, none did. This is one simulated table. How much you can notice in yours depends on the model and on what changes.

`PowerChange` compares how much a feature tells about the label. It also warns when a feature tells the opposite of before, such as when a sign was lost.

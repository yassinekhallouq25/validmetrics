# User guide

How to use validmetrics, from the first report to checks of your own. New here? Read the first five parts, and come back for the rest when you need it. [CHECKS.md](CHECKS.md) describes every check, and [PRODUCTION.md](PRODUCTION.md) is about a model that is live.

- [Install](#install)
- [Your first report](#your-first-report)
- [Say what your columns are](#say-what-your-columns-are)
- [Pick a suite](#pick-a-suite)
- [Read the report](#read-the-report)
- [Get the rows behind a problem](#get-the-rows-behind-a-problem)
- [Set your own limits](#set-your-own-limits)
- [Adjust a check](#adjust-a-check)
- [Stop a pipeline](#stop-a-pipeline)
- [Values that can't be right](#values-that-cant-be-right)
- [Rules for rows](#rules-for-rows)
- [Compare groups and models](#compare-groups-and-models)
- [Track results over time](#track-results-over-time)
- [Command line](#command-line)
- [Write your own check](#write-your-own-check)
- [When something doesn't work](#when-something-doesnt-work)
- [Good to know](#good-to-know)

## Install

```bash
pip install -e .
```

Run this in the folder of the package, the one with `pyproject.toml` in it. It needs Python 3.9 or newer, and brings numpy, pandas, scipy and scikit-learn. For notebooks, add `pip install jupyter`.

## Your first report

This example is complete. It makes up some customers, trains a model that predicts who leaves, and checks both:

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

import validmetrics as vm

rng = np.random.default_rng(0)
df = pd.DataFrame({
    "customer_id": range(2000),
    "months": rng.integers(1, 60, 2000),
    "bill": rng.normal(60, 15, 2000).round(2),
})
leaves = df["bill"] - df["months"] + rng.normal(0, 20, 2000) > 30
df["churned"] = np.where(leaves, "yes", "no")

train_df, test_df = train_test_split(df, test_size=0.3, random_state=0)
model = RandomForestClassifier(random_state=0)
model.fit(train_df[["months", "bill"]], train_df["churned"])

train = vm.Dataset(train_df, label="churned", index="customer_id", name="Train")
test = vm.Dataset(test_df, label="churned", index="customer_id", name="Test")

report = vm.full_suite().run(test, train, model=model)
report.save_html("report.html")
```

Open `report.html` in a browser. In a notebook, write `report` on the last line of a cell instead, and it shows up below.

The rest of this guide goes on with these names, and some examples add a column, such as `plan` or `comment`.

With your own data, it is always these three steps:

1. **Wrap each table** in a `Dataset`, and say which column is the label.
2. **Run a suite.** The first table is the one to judge. The second is the one to compare with, usually the training data. So it is `run(test, train)`, not the other way round.
3. **Look at the report**, or let your code decide with `report.passed` and `report.raise_if_failed()`.

You don't need all of it. These work too:

```python
vm.integrity_suite().run(df)                            # one table, no label, no model
vm.drift_suite().run(test_df, train_df)                 # two tables, no model
vm.FeatureDrift().run(test, train)                      # a single check
```

## Say what your columns are

Everything that you don't name is a feature. So name the columns that aren't, above all IDs and dates:

| Argument | What it is | Example |
|---|---|---|
| `label` | the column to predict | `label="churned"` |
| `index` | an ID, which the model doesn't get | `index="customer_id"` |
| `datetime` | when a row happened | `datetime="created_at"` |
| `prediction` | what your model said, if you stored it | `prediction="pred"` |
| `proba` | its probability: one column with two classes, else `{class: column}` | `proba="p_yes"` |
| `features` | only these columns are features | `features=["months", "bill"]` |
| `cat_features` | codes that look like numbers | `cat_features=["postcode"]` |
| `text_features` | free text, such as comments | `text_features=["comment"]` |
| `task` | `"classification"` or `"regression"`, when the report guessed wrong | `task="regression"` |
| `name` | what the report calls this table | `name="Test"` |
| `trained_on` | for a reference: whether the model learned from these rows. With False, a drop in quality always fails | `trained_on=False` |

A model gets the features as a table, in the order of your columns. If it was trained on fewer of them, list those in `features`. If you prepare the data before it reaches the model, pass the whole scikit-learn pipeline as `model`, or store the predictions.

It makes no difference how a column is stored. Numbers and dates are read as such, also when they come from a database as `Decimal` or as Python objects, and 1, 1.0 and `True` are the same value on two sides. Your model, your own rules and your own costs still get the table exactly as you passed it.

### Without a model

Point to the predictions that you stored:

```python
batch = vm.Dataset(batch_df, label="churned", prediction="pred", proba="p_yes")
reference = vm.Dataset(old_df, label="churned", prediction="pred", proba="p_yes")
vm.monitoring_suite().run(batch, reference)
```

### A model of another kind

The model needs a `predict` that takes a table with your features, as those of scikit-learn, LightGBM, XGBoost and CatBoost do. For probabilities it needs `predict_proba` too, with one column for each class. Anything else gets a small shell, such as the booster that `xgboost.train` returns:

```python
class Booster:
    classes_ = ["no", "yes"]

    def predict_proba(self, X):
        chance = booster.predict(xgboost.DMatrix(X, enable_categorical=True))
        return np.column_stack([1 - chance, chance])

    def predict(self, X):
        return np.where(self.predict_proba(X)[:, 1] >= 0.5, "yes", "no")

vm.full_suite().run(test, train, model=Booster())
```

### Classes or amounts?

The top of the report says what it took as your task, such as "Predicts churned (2 classes)". A label with a few different whole numbers, such as 1 to 5 stars, could be classes or amounts. It counts as classes, and you get a warning. To settle it, say so: `vm.Dataset(df, label="stars", task="regression")`.

With one probability per class, each row has to add up to 1, apart from what rounding explains. A 0.3 was between 0.25 and 0.35, so 0.3, 0.3, 0.3 and 0 are fine, and 0.4, 0.4 and 0 can't be: they were 0.95 at most. That is judged for each row by its own number of decimals, up to six, or by its number of significant digits, from three to six. What counts is how a number is printed, so a 0.3 is one with 16, 32 and 64 bits. The columns can have different types, and that makes no class the more likely one. So 20 classes with one decimal are fine, and a forgotten class, nothing but zeros or the outputs of separate models are not. 20 classes with 0.1 each pass, because 20 times 0.05 becomes that when halves are rounded up. A sum up to 0.0000055 away from 1 counts as 1, because that is how exact numbers with 32 bits are. Only columns of the type `float16` get more room than that, and no more than their own precision explains. If you turned such numbers into another type, divide each row by its sum.

The other rows that are off are corrected before they are scored. Each of their probabilities moves by the same part of what rounding explains, and never by more, so their order stays. ROC AUC, average precision, log loss, `Calibration`, the comparison with a small tree and your own metrics use the corrected ones. With two classes, the probability of the positive one always counts exactly as you gave it, because a threshold is about that. So `ThresholdExplorer`, `GainsCurve` and `threshold=` never use a corrected number, and a second column changes nothing. Where only one of the two is missing, it is what the other one leaves over, counted in decimals: beside a 0.8 it is 0.2, and that reaches a threshold of 0.2. With more classes, a row that lacks one of them has no probability. The checks tell how many rows were corrected, and `rebuilt_probas` has the number.

With `threshold=`, a row is positive when its probability is at least that number. For columns of the type `float32` or `float16`, both sides are the decimal numbers that you see when you print them: a 0.7 is stored as 0.699999988 there, and counts as 0.7. Only the type of the column decides that. In a `float64` column, 0.699999988 is less than 0.7. So a file such as CSV, or a table that you joined with another one, can only give what it still has.

Of two classes, the last one in order is the positive one, such as "yes" after "no" or 1 after 0. That is the class a single `proba` column belongs to. If yours is another one, name it: `suite.run(batch, reference, positive="fraud")`.

When there are probabilities and no predictions, the most likely class is the prediction. If two or more share the first place, the first of them counts, and `MissingPredictions` tells how many rows that are (`tied_rows`). To leave them out would raise the score, because they are the hard ones. But when every class of a row has the same probability, such as after 40 of them were rounded to 0, nothing speaks for any class. Such a row has no prediction (`undecided_rows`), and still counts for scores such as log loss. A row of zeros is only accepted when the decimals of the other complete rows explain it. If your model did pick a class, give it with `prediction=`.

## Pick a suite

| Suite | Use it for | Needs |
|---|---|---|
| `integrity_suite()` | Is the data itself sound? | one dataset, such as your raw data |
| `split_suite()` | Is this train/test split fair? | two datasets |
| `drift_suite()` | Has the data moved? | two datasets |
| `performance_suite()` | How good is the model, and where does it fail? | labels and predictions |
| `release_suite()` | Can this model go live? | two datasets, labels and predictions |
| `monitoring_suite()` | The checks worth running on every batch | two datasets |
| `full_suite()` | Everything that needs no settings | whatever you have |

The first four are the families of a report. For one report per family, run each on the data it is about:

```python
raw = vm.Dataset(df, label="churned", index="customer_id")

vm.integrity_suite().run(raw).save_html("data-quality.html")         # before you split
vm.split_suite().run(test, train).save_html("split.html")
vm.drift_suite().run(test, train, model=model).save_html("drift.html")
vm.performance_suite().run(test, train, model=model).save_html("model.html")
```

The data quality checks look at one dataset on its own. In a full report, that is the first one you pass.

Checks that lack an input are skipped and say what they need. Checks for another kind of problem are left out, such as the regression checks when you predict classes.

## Read the report

The report starts with an overview. Below it, every check and every feature is a widget that opens right where it is.

- **The overview** has one streak per check. Taller means more serious. Below the streaks are the numbers that matter most in each family of checks, with their limits. Click a streak or a number to open that check.
- **Two filters** work together: the family, such as *Drift*, and the result, such as *Failed* or *Skipped*. The numbers on the buttons tell how many checks they lead to. The list, the table of conditions and *Go through the problems* follow the filters.
- **What needs attention** comes next, with the most serious problem on top. Each line says what was found, which limit it broke, and how far the value is from it. When two checks see the same problem in the same features, such as gaps in a column, they count as one. The second stands below the first, as *same cause*.
- **Open a widget** for why the problem matters and what to do, its conditions, its charts, and a few of the rows behind the problem. The others stay in place. *Go through the problems* opens them one after the other, and the button at the end of each leads to the next.
- **The list on the left** names the problems by result, those that failed first, and then the other parts of the page. It shows where you are, and a click leads there. On a phone, *All problems* leads back from an open one.
- **All conditions** is one table with the limits at which each check warns or fails, the value that was found, and the name of the metric to use in `expect()`.
- **Plots** shows a small copy of every plot in the report, such as the correlation matrix or the ROC curve. Click one to go to it. [CHECKS.md](CHECKS.md#all-plots) lists them.
- **In a matrix of correlations**, pick a cell to see its two features against each other.
- **Code to copy**: the line that solves the problem stands under *What to do*, when there is a simple one. The line that moves the limit, for when you are fine with the result, stands at the end. Values are only replaced when they are wrong for sure. What can be right, such as 'none', a price of 999, or A15 beside A-15, is for you to check first.
- **Problems with the same features** are linked, so a new spelling of a category leads to the drift that it causes.
- **Words with a dotted line**, such as AUC, say what they mean when you point at them.
- **Features** show their distribution, next to that of the reference. Open one for everything known about it: what the checks found, how the label changes with it, and how it moved over time. Any feature name in a check leads there.
- **The search** knows checks, plots and features, also by their usual names: "residuals" finds the errors, and the name of a Deepchecks check finds the one that does the same.
- **Keys**: `/` goes to the search, ← and → go from one widget to the next, and `Esc` closes the open one.

In a notebook and on a phone, everything but the problems starts folded. Jupyter hides the reports in a notebook that was run elsewhere, until you run it yourself or trust it.

## Get the rows behind a problem

```python
test_df[report["MissingValues"].rows]             # look at them
test_df = test_df[~report["RowOverlap"].rows]     # or leave them out
```

`rows` is True for each row of the current data that the finding is about. The report shows a few of them, and a button copies all their numbers. [CHECKS.md](CHECKS.md#checks-that-know-the-rows) lists the checks that have them.

Should the report show no whole rows of your data? `suite.run(test, train, examples=False)` leaves them out, also from the plots with one dot per row, and `rows` still works. Single values can still be there, such as the names of categories, a text of unusual length or an email address in a column of them.

## Set your own limits

```python
suite = vm.Suite("Release gate", [
    vm.FeatureDrift(method="psi").expect("drifted_share", vm.lt(0.2)),
    vm.ClassificationQuality()
        .expect("roc_auc", vm.gte(0.85))
        .expect("recall.yes", vm.no_worse_than_reference(0.05), severity="warn"),
    vm.StatisticsChange().expect("mean.bill", vm.near_reference(0.1)),
    vm.WeakSegments(),
])
```

Or change one limit of a ready-made suite:

```python
suite = vm.full_suite()
suite["FeatureDrift"].expect("drifted_share", vm.lt(0.5))
```

An expectation replaces the defaults on that metric. The *All conditions* table of a report has the defaults and the names of their metrics, and `check.run(...).metrics` has every metric. Comparisons: `lt`, `lte`, `gt`, `gte`, `eq`, `between`, `near_reference`, `no_worse_than_reference`, `no_more_than_chance`.

A distance that you name, such as `psi`, has its usual threshold, and the change also has to be more than chance explains. Without that, small batches raise false alarms: of 120 batches of 150 rows in which nothing had changed, PSI alone flagged 71. When you give a `threshold`, it decides alone: `vm.FeatureDrift("psi", 0.2)`.

## Adjust a check

```python
vm.FeatureDrift().ignore("region")      # leave columns out; the model still gets them
vm.Outliers().only("bill", "months")    # or name the ones to look at
vm.HiddenMissing(also=["tbd", 999])     # your own words, codes and dates for a gap
```

To use the same check twice, give each one a name. The report shows it, and `suite["Bill drift"]`, `report["Bill drift"]` and `suite.require("Bill drift")` find it:

```python
vm.Suite("Weekly", [
    vm.FeatureDrift().only("bill").expect("drifted_share", vm.lte(0)).named("Bill drift"),
    vm.FeatureDrift().ignore("bill").named("Drift of the rest"),
])
```

Does your model say "yes" from a probability of 0.3 instead of 0.5? Give the threshold once, and every check judges the decisions you really make:

```python
vm.full_suite().run(test, train, model=model, positive="yes", threshold=0.3)
```

Are some mistakes worse than others? Say what each row costs, with 0 for no harm:

```python
def cost(true, predicted, rows):
    missed = (true == "yes") & (predicted == "no")
    return missed * rows["bill"]

vm.WeakSegments(cost=cost)    # where mistakes cost the most, instead of where most are made
```

`GroupFairness`, `SegmentHeatmap` and `QualityOverTime` take a `cost` too.

Is a score missing that you need? Add it, and set a limit on it like on any other:

```python
from sklearn.metrics import fbeta_score

def f2(true, predicted, probabilities):
    return fbeta_score(true, predicted, beta=2, pos_label="yes")

vm.ClassificationQuality({"f2": f2}).expect("f2", vm.gte(0.6))
```

It gets the rows with a label and a prediction, and where there are probabilities, only those that have one too. When that is less than 95% of the rows with a label, the check warns. It has to return one finite number. When it doesn't, such as `inf` after a division by zero, a result never passes because of it: the limit counts as not tested, and the check warns. The name has to be a new one: `f1`, `f1.yes` or `reference_f1` are taken, and give an error. `RegressionQuality` takes functions of `(true, predicted)`.

## Stop a pipeline

`report.raise_if_failed()` stops when a check failed or crashed. It also stops when nothing was judged at all, such as drift checks without a reference. With `raise_if_failed(warnings=True)`, it stops at warnings too, whether they are from a check or about your data.

A pass can still rest on too few rows. Then the result says so, and what would have stood out: "With 20 rows of churn, only F1 (macro) below 0.61 would stand out from chance." The overview names these checks, and `result.weak` has the sentence.

Three things only you can say:

- **How good is good enough?** The limits that come with the checks compare: with the reference, with a simple model, with chance. A poor model can pass them all, so set a limit of your own on the score.
- **Which checks have to run?** A check that lacks an input is skipped, and a skipped check stops nothing. Require the ones you count on, and they fail when they can't give a verdict.
- **Does everything have to be checked?** A check that goes through features, groups or rules says which ones it had to leave out, such as `Not checked: age (no values in Test)`. It passes all the same, unless you set a limit on its `coverage`.

```python
suite = vm.full_suite().require("ClassificationQuality", "BaselineComparison", "FeatureDrift")
suite["ClassificationQuality"].expect("f1", vm.gte(0.8))
suite["FeatureDrift"].expect("coverage", vm.eq(1))
suite.run(test, train, model=model).raise_if_failed()
```

A check with nothing left to check is skipped, so it never passes on empty columns. And when a limit of yours can't be tested, such as one on ROC AUC without probabilities, the check needs a look. If you require it, it fails.

Rows without a prediction count for no score, so `MissingPredictions` tells how many there are. It warns as soon as there is one, and fails above 5%. To allow more: `suite["MissingPredictions"].expect("missing_share", vm.lte(0.2))`. A row with a prediction but no probability still counts for F1, only not for scores such as ROC AUC, and you get a warning. Rows without a label are only counted, because labels often arrive later.

`astype(str)` turns every gap into the text "nan", which is a class like any other. `MissingPredictions` warns about it when the label has no such class.

## Values that can't be right

Among numbers, `integrity_suite()` finds the few that are far beyond the rest of their column, such as an age of 999. The long tail of incomes or prices is left alone.

Among dates, it finds those that stand for a gap, such as 1900-01-01 or 0000-00-00, and slips such as the year 2204. Dates that a CSV file left as strings count as dates, and so do numbers such as 20240301, which data warehouses like.

Among strings, it finds gaps written as 'N/A', one category spelled several ways, numbers mixed with words or stored as text in some rows only, amounts such as $1,234.50 that are only text, values made only of symbols, broken characters and odd lengths.

All of this goes for the label too. A value such as 'none' can be a gap in one column and a category in another, beside 'mild' and 'severe'. The result tells you, and no code replaces it unless you name it: `vm.HiddenMissing(also=["none"])`.

Long free text, such as comments, is recognised by itself. Drift, outliers, leakage and the other checks see it through 14 numbers, such as its length and how many words it has. You can also say which column is what:

```python
vm.Dataset(df, label="churned", index="customer_id", text_features=["comment"], cat_features=["postcode"])
```

## Rules for rows

```python
from validmetrics import rules as r

vm.RowRules({
    "months": r.in_range(0, 600),
    "signed_up": r.in_range("2015-01-01", "2026-12-31"),
    "plan": r.in_list(["Basic", "Plus", "Pro"]),
    "email": [r.not_null(), r.matches(r".+@.+\..+")],
    "comment": [r.length(1, 2000), r.no_words(["test", "asdf"])],
})
```

`r.apply(df, rules)` returns the result for every row, and `r.broken(value, rules)` checks a single value. Only `not_null` judges missing values. The result tells how many the other rules had to skip.

The usual limits are on `pass_share`, the share of all rows that break no rule. In a column with many gaps, that says little: when 199 of 200 values are missing and the last one is wrong, 99.5% break no rule. `judged_pass_share` is the share of the rows that have a value to judge, so 0% there. To set a limit on it: `.expect("judged_pass_share", vm.gte(0.95))`.

## Compare groups and models

```python
vm.GroupFairness("region", control="plan").run(test, model=model)
vm.ModelComparison({"current": model, "candidate": new_model}).run(test)
vm.GroupBy(vm.FeatureDrift(), "region").run(test, train)
```

`GroupFairness` judges how well each group is predicted. With two classes, that includes the recall of the positive one: the same accuracy can hide that the model finds every positive row of one group, and none of another. Each can be predicted equally well and still get very different answers. The report tells how often each group gets the positive class, but only you can say how large that gap may be:

```python
vm.GroupFairness("region").expect("selection_gap", vm.lte(0.2))
```

`GroupBy` checks the 12 largest groups with at least 50 rows and says which others it left out. `max_groups` and `min_rows` change that.

## Track results over time

For a model in production, `Monitor` does this for you, and says when someone has to look. See [From release to production](PRODUCTION.md). By hand, it goes like this:

```python
history = vm.History("runs")
history.add(report, at=pd.Timestamp("2026-12-01"))    # when the data is from
history.save_html("trends.html")       # charts with the warn and fail zones shaded
history.to_frame()
```

The page starts with what changed since the run before: what now fails, what now needs a look, and what is fine again. Beside each check it shows one streak per run, so you see when something started to go wrong. For many models at once, there is a [live dashboard](PRODUCTION.md#a-live-dashboard).

A second report for the same date takes the place of the first one, so a script can run again. To keep both, such as one for each region, give them `tags={"region": "north"}`. The page and the table name them.

Each run is a small JSON file of metrics and findings, with the same content as `report.to_json()`. Findings can name columns and categories, but whole rows are never stored. A damaged file is left out, with a warning that says which one and why.

Do you read these files with a program of your own? They have a `schema_version`. It goes up when a part changes its meaning or is no longer there, while new parts can come at any time. Files of all older versions stay readable here.

## Command line

```bash
validmetrics run --current new.csv --reference train.csv --label target --suite drift --html report.html
validmetrics history runs --html trends.html
validmetrics dashboard --history runs
```

It reads CSV, TSV, Parquet and JSON files, and text files packed as `.gz`, `.bz2`, `.xz` or `.zip`. A semicolon or a tab between the columns, a decimal comma and the other ways in which Excel saves a text are recognised. If the command isn't found, use `python -m validmetrics`.

In a CSV file, codes stay as they are written. `01234` is not the number 1234, and `NA` is Namibia or North America where all others are short codes in capitals, such as `DE` and `US`. Anywhere else, and in the label, the predictions and the dates, `NA` is a gap.

`validmetrics run` prints what it took as your task, what the checks found, and which ones need a look. Exit code 1 means that a check failed. 2 means that there is no verdict, because the input could not be read or nothing could be judged with it. Use `--fail-on warn` or `--fail-on never` to change that, and `--require FeatureDrift` for a check that must not be skipped. `validmetrics run --help` lists all options, such as `--task regression`, `--threshold 0.3`, or `--no-examples` for a report without rows of your data.

## Write your own check

```python
@vm.check("Refund rate", group="Business", labels={"rate": ("Refund rate", "pct")})
def refund_rate(ctx):
    by_plan = ctx.current.df.groupby("plan")["refunded"].mean()
    return vm.Outcome(
        {"rate": float(ctx.current.df["refunded"].mean())},
        "Refunds by plan.",
        [vm.blocks.bars("Refund rate by plan", [{"label": k, "value": v} for k, v in by_plan.items()], "pct")],
    )

suite = vm.monitoring_suite() + refund_rate().expect("rate", vm.lt(0.05))
```

Two more things that an outcome can hold:

- `rows`, when it is about certain rows: True or False for each row. The report shows a few of them.
- `coverage`, when it goes through several things and some can't be checked: `vm.Coverage("plan", 3, {"Trial": "fewer than 20 rows"})`. The first number is how many were checked. The result tells what was left out, and with 0 the check is skipped.

A check that you reuse is better off as a class, with a method for each of its three steps. All checks here are made this way:

```python
class RefundRate(vm.Check):
    name = "Refund rate"
    group = "Business"
    question = "Do we pay back more than usual?"
    labels = {"rate": ("Refund rate", "pct")}

    def measure(self, ctx):  # the only step that sees the data and the model
        refunded = ctx.current.df["refunded"]
        by_plan = refunded.groupby(ctx.current.df["plan"]).mean()
        return vm.Measured({"rate": float(refunded.mean())}, by_plan=by_plan)

    def default_conditions(self, found):  # the limits on the numbers
        return [vm.Condition("rate", vm.lt(0.05), "fail")]

    def show(self, found):  # the words and the charts
        items = [{"label": k, "value": v} for k, v in found.by_plan.items()]
        return vm.Shown("Refunds by plan.", [vm.blocks.bars("Refund rate by plan", items, "pct")])
```

So you can have the numbers without the report: `result.metrics` has those that limits work on, and `result.data` all others, here `result.data["by_plan"]`. `vm.Measured` takes `rows` and `coverage` too. For a metric that can be None, say why in `no_value={"rate": "nobody has paid yet"}`, for whoever sets a limit on it. A result has None for `nan` and `inf` too. An infinite number can break a limit, but it never keeps to one.

What `measure` can ask `ctx` for:

| Name | Gives |
|---|---|
| `ctx.current`, `ctx.reference` | the datasets, with the table in `.df`, exactly your own one in `.given`, and the roles in `.label`, `.features` and so on. Without a reference, that one is `None` |
| `ctx.model`, `ctx.task`, `ctx.classes` | the model, what it predicts, and its classes with the positive one last |
| `ctx.predictions.scored()` | the rows with both a label and a prediction, as `.y` and `.pred`. For the reference: `scored("reference")` |
| `ctx.predictions.chances()` | the rows with both a label and probabilities, as `.y` and `.proba`, with one column for each of `ctx.classes` |
| `ctx.frames.of()` | the features as numbers and categories, with free text described in numbers |

Add `requires = ("label", "predictions")` to the class when it can't do without them. Then the check is skipped, with the reason, when one is missing.

## When something doesn't work

| What you see | Why, and what to do |
|---|---|
| Everything looks swapped: "worse than Test" | The tables are in the wrong order. The one to judge comes first: `run(test, train)` |
| Many checks are skipped | Each one says what it lacks, such as a model, a label or a second table. Pick *Skipped* in the report to read them |
| `Columns not found in the data` | A name in `Dataset(...)` is spelled differently in the table |
| An error from your model about feature names or shapes | It was trained on other columns. List the right ones in `features`, or name the ID and the date in `index` and `datetime` |
| `can't be both the label and ...` | One column has two roles. Keep one |
| The report treats amounts as classes, or the other way round | Say `task="regression"` or `task="classification"` |
| Precision and recall are about the wrong class | Say which one is positive: `run(..., positive="fraud")` |
| `Nothing was judged` | No check had what it needs. For drift, pass a second table |
| A check fails, but you are fine with the result | Move its limit. The report has the line to copy under *Fine as it is?* |
| The report stays hidden in a notebook | Jupyter hides it in a notebook that was run elsewhere. Run it yourself, or trust it |

## Wide and sparse tables

Checks work with a dense copy of each sparse column, because every version of pandas counts and joins sparse ones in its own way. The model still gets your table as it is. So the memory depends on rows × columns, and not on how many of the numbers are zero. That can be a lot more than the table itself takes:

| pandas 3, 20,000 rows, 1% not zero | Your table | One dense copy | Most at once, `integrity_suite` | Most at once, `drift_suite` |
|---|---|---|---|---|
| 100 columns | 0.2 MB | 16 MB | 90 MB | 90 MB |
| 250 columns | 0.6 MB | 40 MB | 230 MB | 250 MB |
| 1,000 columns | 2.4 MB | 160 MB | 990 MB | 980 MB |

As a rule of thumb, have 6 times rows × columns × 8 bytes free with pandas 3, and 10 times with older versions, which copy more. 100,000 rows with 10,000 columns would need 48 GB or 80 GB, so don't pass such a table as it is. Two things help:

- **Fewer columns.** Keep those that matter before you make the `Dataset`: `vm.Dataset(df[some])`. `features=` alone doesn't save memory, because the other columns are copied too. Check the text or the category that the columns were made from, rather than a thousand columns with 0 and 1.
- **Fewer rows.** `df.sample(20_000, random_state=0)` is enough for most checks. Those that look for single rows, such as `DuplicateRows`, then only see these.

The dense copy also takes time: with 1,000 columns, each suite ran for up to a minute. To measure it on your computer, run [examples/memory.py](../examples/memory.py) with your number of rows and columns: `python examples/memory.py 20000 500`.

## Good to know

- Default limits are sensible starting points, not standards. Set your own for anything that blocks a release.
- A mix-up in the input stops the run with a message that says what to do: a label that is also a feature or the prediction, percentages or raw scores instead of probabilities, predictions such as 0.73 or "yes" for a label with 0 and 1, names such as "high" where amounts should be, and two datasets with different tasks.
- What only looks like a mix-up gives a warning, and the report repeats it on top: probabilities that seem to belong to another class, a label that holds both 1 and "1", amounts that are stored as text, a feature that only counts the rows, a label or date that only one of the two datasets knows, and predictions that only the reference has. `report.doubts` has them too.
- A class goes by its name, however it is stored: 1, 1.0 and "1" are the same one, also when the label has one of them and the prediction another. In a label of two classes, so are True and 1. A file or a database often changes the type of a column on the way.
- When you predict an amount, no score counts a label such as "unknown" or infinity. You get a warning that says how many there are, and `MissingPredictions` keeps them apart from rows whose label has not arrived yet.
- Dates without a time zone count as UTC, so dates from different time zones compare as they should. `RowOverlap` compares times to the microsecond, because many files keep no more than that.
- Two numbers that only differ in the last digit, such as 0.1 + 0.2 and 0.3, count as the same one when the distribution or the categories of a column are compared with the reference. That covers a few steps of rounding and no more. Scores, IDs, classes, `RowOverlap`, whole numbers and `rules.equals` are exact.
- Whole numbers keep all of their digits, also beyond 2**53, where a float would round them. When a label holds such numbers and they are too far apart to score exactly, you get a warning.
- Reports contain column names, category values, distributions, some example rows, and up to 400 random rows of each dataset as dots in plots. Treat them like the data they describe. `examples=False` leaves out the rows and the dots, not the rest.
- 300,000 rows with 39 features take under a minute for the full suite on two CPU cores.
- It is for tables only. There are no checks for whole texts, images or rankings.
- `FeatureDrift` decides by size and evidence together. That goes for a distance that you name too, unless you give a threshold. A test that you name, such as `ks`, decides by evidence alone.
- [CHANGELOG.md](../CHANGELOG.md) lists what is new in each version.

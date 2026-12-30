<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
    <img alt="validmetrics" src="docs/images/logo-light.svg" width="380">
  </picture>
</h1>

<p align="center">
  <b>Find what is wrong with your data and your model before your users do.</b><br>
  64 checks for tables, in one report that you can click through.
</p>

<p align="center">
  <a href="https://github.com/yassinekhallouq25/validmetrics/actions/workflows/ci.yml"><img alt="Tests" src="https://github.com/yassinekhallouq25/validmetrics/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/yassinekhallouq25/validmetrics/releases"><img alt="Latest release" src="https://img.shields.io/github/v/release/yassinekhallouq25/validmetrics?color=8250df"></a>
  <img alt="Python 3.9 or newer" src="https://img.shields.io/badge/python-3.9%2B-3b55e6">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-1f9d6b"></a>
  <img alt="Works with pandas and scikit-learn" src="https://img.shields.io/badge/works%20with-pandas%20%7C%20scikit--learn-d99a1c">
</p>

<p align="center">
  <a href="https://yassinekhallouq25.github.io/validmetrics/examples/report.html"><b>Live demo</b></a> |
  <a href="docs/GUIDE.md">User guide</a> |
  <a href="docs/CHECKS.md">All checks</a> |
  <a href="examples/validation_demo.ipynb">Notebook</a>
</p>

<p align="center">
  <a href="https://yassinekhallouq25.github.io/validmetrics/examples/report.html"><img alt="A report on a churn model: the overview, a drifted feature, a group of customers that the model gets wrong, and all plots" src="docs/images/report.gif" width="100%"></a>
</p>

## What it checks

| | The question | What it finds |
|---|---|---|
| **Data quality** | Is the data itself sound? | gaps, also hidden ones such as "N/A", repeated rows, one category spelled several ways, impossible values, columns that give the answer away |
| **Split** | Is the test fair? | rows, IDs and dates that are in both train and test |
| **Drift** | Has the data moved? | features, labels and predictions that no longer look like the training data |
| **Model** | How good is it, and where does it fail? | scores that dropped, groups it gets wrong, probabilities you can't trust, simple models that do just as well |
| **Batch** | Did new data arrive as it should? | batches that are empty, far too small, old or missing |

## Get started

```bash
pip install git+https://github.com/yassinekhallouq25/validmetrics.git
```

It needs Python 3.9 or newer, and brings numpy, pandas, scipy and scikit-learn.

**Check a table.** No model and no label needed:

```python
import validmetrics as vm

vm.integrity_suite().run(df)
```

**Check a model** on test data, against the data it was trained on:

```python
train = vm.Dataset(train_df, label="churned", index="customer_id", name="Train", trained_on=True)
test = vm.Dataset(test_df, label="churned", index="customer_id", name="Test")

report = vm.full_suite().run(test, train, model=model)
report                              # shows up in a notebook
report.save_html("report.html")     # or as one file, to open or send
```

The [user guide](docs/GUIDE.md) goes on from here, starting with an example that you can copy and run.

## How it works

1. **A check** answers one question, such as "Which features no longer look like Train?". A **suite** is a list of checks. Take a ready-made one, or [write your own](docs/GUIDE.md#write-your-own-check).
2. **Every check has limits** at which it warns or fails. They come with sensible defaults, and changing one takes one line:

   ```python
   suite = vm.full_suite()
   suite["ClassificationQuality"].expect("f1", vm.gte(0.8))
   ```

3. **The report** puts the most serious problem on top. Open a check to see its limits, its charts, some of the rows behind the problem, why it matters, and what to do about it.
4. **Your code gets the same verdict.** `report.raise_if_failed()` stops a pipeline when a check fails.

## Watch a model in production

Check every batch against the data that the model was trained on:

```python
monitor = vm.Monitor(train, model=model, history="runs", every="7D")
result = monitor.check(batch_df)

result.alerts                       # what needs someone now. Often empty
monitor.save_html("trends.html")    # all batches over time
```

Broken data is an alert at once. Drift and lower scores have to show up twice in a row, and count only when they go beyond what normal weeks do. On [30 weeks of real flights](docs/PRODUCTION.md#on-real-data), that makes two alerts instead of one nearly every week.

To see all models on one page that updates itself, run `validmetrics dashboard --history runs`. [More about the dashboard](docs/PRODUCTION.md#a-live-dashboard).

<p align="center">
  <a href="https://yassinekhallouq25.github.io/validmetrics/examples/trends.html"><img alt="Eight weeks of the same model: which checks fail now, since when, and how the scores moved" src="docs/images/monitoring.gif" width="100%"></a>
</p>

It works with the tools you have: only models that pass become the champion in **MLflow**, alerts go to **Slack** or **email**, and any scheduler can run it. [From release to production](docs/PRODUCTION.md) shows how.

## Without Python code

```bash
validmetrics run --current new.csv --reference train.csv --label churned --html report.html
```

## Learn more

| | |
|---|---|
| [User guide](docs/GUIDE.md) | how to use it, step by step, and what to do when something doesn't work |
| [From release to production](docs/PRODUCTION.md) | releases, batches, alerts and MLflow |
| [All checks](docs/CHECKS.md) | what each one finds, its limits, and how it compares with Deepchecks and Evidently |
| [Examples](examples) | a [first script](examples/quickstart.py), [real flights](examples/flights.py), a [memory benchmark](examples/memory.py), and a [notebook](examples/validation_demo.ipynb) with its results |
| [Changes](CHANGELOG.md) | what is new in each version |

## Contribute

Found a bug, or missing a check? [Open an issue](https://github.com/yassinekhallouq25/validmetrics/issues). [Working on the code](CONTRIBUTING.md) explains how it is organised, how to add a check, and how to run the tests.

[MIT license](LICENSE).

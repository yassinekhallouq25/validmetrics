# validmetrics

Validate ML data and models before release, then track drift and quality after it. 56 checks for tables, with interactive reports that work in a notebook or as a single HTML file.

- **Data quality**: gaps, repeated rows, mixed spellings, impossible values, leaks
- **Split**: rows and dates that are in both train and test
- **Drift**: what moved since training, in single features and all together
- **Model**: scores, weak segments, calibration, errors, and how it compares with simple models

[![A report: 4 of 48 checks failed, with the most serious problems on top](docs/images/report.png)](https://yassinekhallouq25.github.io/validmetrics/examples/report.html)

**[Try this report live](https://yassinekhallouq25.github.io/validmetrics/examples/report.html)**, or [the one that follows a model over eight weeks](https://yassinekhallouq25.github.io/validmetrics/examples/trends.html). Each check opens where it is, with its limits, its charts and what to do:

![The feature drift check, opened: which features moved, how far, and what to do about it](docs/images/check.png)

It covers what people use Deepchecks and Evidently for on tabular data. The code is written from scratch and shares none with either project.

## Install

```bash
pip install -e .                 # from this folder
python examples/quickstart.py    # a churn model, then eight weeks of monitoring
```

Needs Python 3.9 or newer, numpy, pandas, scipy and scikit-learn. Reports load nothing from the network.

## Use it

```python
import validmetrics as vm

train = vm.Dataset(train_df, label="churned", index="customer_id", name="Train")
test = vm.Dataset(test_df, label="churned", index="customer_id", name="Test")

report = vm.full_suite().run(test, train, model=model)
report                              # interactive widget in a notebook
report.save_html("report.html")     # the same thing as one file
report.raise_if_failed()            # stops a CI job
```

The first table is the one to judge, the second is the one to compare with. No model at hand? Point to stored predictions instead. Only one table? `vm.integrity_suite().run(df)` checks the data on its own.

Your own limits take one line each:

```python
suite = vm.full_suite()
suite["ClassificationQuality"].expect("f1", vm.gte(0.8))
```

And it runs without any Python code:

```bash
validmetrics run --current new.csv --reference train.csv --label churned --html report.html
```

## Learn more

| | |
|---|---|
| [User guide](docs/GUIDE.md) | how to use it, step by step, and what to do when something doesn't work |
| [All checks](docs/CHECKS.md) | what each one finds, its limits, and how it compares with Deepchecks and Evidently |
| [Examples](examples) | a [script](examples/quickstart.py), a [notebook](examples/validation_demo.ipynb) with its results, and the two reports above |
| [Changes](CHANGELOG.md) | what is new in each version |
| [Working on the code](CONTRIBUTING.md) | how it is organised, how to add a check, and how to run the tests |

## License

[MIT](LICENSE)

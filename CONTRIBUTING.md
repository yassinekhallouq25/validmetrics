# Working on the code

## How the code is organised

Everything is in `src/validmetrics/`. Each part may only use itself and those above it in this table, and a test makes sure of that. The one exception is that a single result can show itself as a page.

| Part | Holds | Files |
|---|---|---|
| on top | what everything else can use | `errors.py`, `version.py`, `wording.py` for numbers and names in sentences, `snippets.py` for code to copy |
| `calc/` | calculations on plain columns, without datasets or checks | `values.py`, `kinds.py`, `dates.py`, `text.py`, `damage.py` and `ranges.py` for single columns, `placeholders.py` for what stands for a gap, `spelling.py`, `rows.py`, `counts.py`, `describe.py`<br>`drift.py` with its `distances.py` and `significance.py`<br>`relations.py`, `scores.py`, `segments.py`, `encode.py` |
| `data/` | what a check gets to see | `context.py` for all of it, `dataset.py` for a table and its roles, `target.py` for the task and its classes, `predictions.py`, `frames.py` for the features ready for analysis, `mixups.py` for input that can't be right |
| `display/` | what a check can show | `blocks.py` for charts and tables, `examples.py` for rows of the data |
| `core/` | what a check is | `check.py`, `function.py` for a check that is a function, `inputs.py` for what it needs, `limits.py`, `coverage.py`, `results.py`, `status.py` |
| `rules.py` | the rules for rows | |
| `checks/` | the checks, by family | see below |
| `report/` | what comes of the results | `report.py`, `export.py` and `history.py` for files<br>`one_run.py` and `trends.py` for the two pages, with `story.py`, `profiles.py`, `gauges.py` and `terms.py` for what is on them<br>`page.py` and `assets/` for how they look |
| `suites.py` | what a suite is, and the ready-made ones | |
| `monitoring/` | watching a model after its release | `monitor.py` for one batch after the other, `reference.py` for what they are compared with, `usual.py` for how much normal ones differ, `alerts.py` for what needs someone |
| `cli.py` | the command line | |
| `integrations/` | links to other tools. Nothing else may use them | `mlflow.py`, `messages.py` for Slack and email |

In `checks/`, the families don't use each other. Each has a `base.py` with what all of its checks build on, and what several families need is in `shared/`:

| Family | Its question | Files |
|---|---|---|
| `quality/` | Is one table sound? | `columns.py`, `rows.py`, `labels.py`, `strings.py`, `gaps.py`, `extremes.py`, `links.py` for columns that go together, `leaks.py` for what gives the label away |
| `split.py` | Is a train/test split fair? | |
| `drift/` | Has the data moved? | `schema.py`, `distributions.py`, `multivariate.py`, `categories.py`, `ranges.py`, `gaps.py`, `links.py` for correlations and predictive power |
| `model/` | How good is the model? | `classification.py`, `probabilities.py`, `regression.py`, `multilabel.py`, `gaps.py` for missing predictions, `segments.py`, `groups.py`, `over_time.py`, `rivals.py` for other models, `inside.py` for the model itself<br>`scoring.py` and `per_row.py` with what several of them need |
| `batch.py` | Did a batch arrive as it should? | |
| `rules.py`, `by_group.py` | Your own rules, and any check once per group | |
| `shared/` | | `links.py`, `outside.py`, `statistics.py` |

## Add a check

1. Write the class in the file of its subject, with [its three steps](docs/GUIDE.md#write-your-own-check).
2. Add it to the list in the `__init__.py` of its family.
3. Describe it in `docs/CHECKS.md`.

The tests tell you when a step is missing.

## Tests

```bash
pip install -e ".[dev]"
pytest
ruff check      # long lines, unused names, functions that do too much
ruff format     # one style for all code
```

The folders in `tests/` are those of the package, and each file of checks has its own file there. `samples.py` has the made-up data that several tests use, and `runs/` one real export of each version that stored something else than this one.

## Examples and pictures

`python examples/quickstart.py` writes `report.html` and `trends.html` where you run it. When the look of the reports changes, put new ones in `examples/`, run the notebook again, and record new pictures for `docs/images/`, in the dark theme. The live reports are the files in `examples/`, served by GitHub Pages. The empty file `.nojekyll` tells it to leave them as they are.

# Working on the code

## Branches

| Branch | Holds |
|---|---|
| `main` | what is released. Nothing is changed here directly |
| `dev` | what comes next. All work starts from here |

```bash
git switch dev
git pull
# change something, then
git add -A
git commit -m "fix(alerts): say since when a check fails"
git push
```

A bigger change gets a branch of its own from `dev`, such as `feat/deployment-check`, and a pull request back to `dev`.

## Commits

One change for each commit, with its code, its tests and its documentation. The first line follows [Conventional Commits](https://www.conventionalcommits.org): what kind of change it is, where, and what it does.

| Start | For |
|---|---|
| `feat` | something new |
| `fix` | something that was wrong |
| `docs` | documentation and examples |
| `refactor` | the same behaviour with better code |
| `test` | tests only |
| `ci` | the automatic tests and releases |
| `chore` | upkeep, such as a new version |

A `!` before the colon, such as `feat(batch)!:`, says that people have to change their code. Below the first line goes the reason, when it isn't obvious.

## Versions and releases

Every release has a tag such as `v0.14.1`. The numbers follow [Semantic Versioning](https://semver.org). Until 1.0, the middle one goes up for something new or for a change that breaks code, and the last one for fixes.

1. On `dev`, change the number in `src/validmetrics/version.py` and describe the version at the top of `CHANGELOG.md`. Commit both as `chore(release): 0.15.0`.
2. Open a pull request from `dev` to `main`, and wait for the tests.
3. Merge it with **Create a merge commit**. The other two ways rewrite the commits, and then `dev` and `main` no longer share them.

The rest happens by itself: when the tests pass on `main`, the tag and the release are made, with the text from the changelog and the package to download. A version that has a tag already is left alone. So never add a tag by hand.

Afterwards, bring `dev` up to date:

```bash
git switch dev
git pull origin main
git push
```

## How the code is organised

Everything is in `src/validmetrics/`. Each part may only use itself and those above it in this table, and a test makes sure of that. The one exception is that a single result can show itself as a page.

| Part | Holds | Files |
|---|---|---|
| on top | what everything else can use | `errors.py`, `version.py`, `wording.py` for numbers and names in sentences, `snippets.py` for code to copy |
| `calc/` | calculations on plain columns, without datasets or checks | `storage.py` for how a column is stored, `values.py`, `kinds.py`, `dates.py`, `text.py`, `damage.py` and `ranges.py` for single columns, `placeholders.py` for what stands for a gap, `spelling.py`, `rows.py`, `counts.py`, `describe.py`<br>`drift.py` with its `distances.py` and `significance.py`<br>`relations.py`, `scores.py`, `segments.py`, `encode.py`, `settings.py` for those of a model, without its secrets |
| `data/` | what a check gets to see | `context.py` for all of it, `dataset.py` for a table and its roles, `target.py` for the task and its classes, `predictions.py`, `frames.py` for the features ready for analysis, `mixups.py` for input that can't be right |
| `display/` | what a check can show | `blocks.py` for charts and tables, `examples.py` for rows of the data |
| `core/` | what a check is | `check.py`, `function.py` for a check that is a function, `inputs.py` for what it needs, `limits.py`, `coverage.py`, `results.py`, `status.py` |
| `rules.py` | the rules for rows | |
| `checks/` | the checks, by family | see below |
| `report/` | what comes of the results | `report.py`, `export.py`, `history.py`, `levels.py` and `locks.py` for files<br>`one_run.py` and `trends.py` for the two pages, with `story.py`, `profiles.py`, `gauges.py`, `reasons.py` for why a problem matters, and `terms.py` for what is on them<br>`page.py` and `assets/` for how they look |
| `suites.py` | what a suite is, and the ready-made ones | |
| `monitoring/` | watching a model after its release | `monitor.py` for one batch after the other, `reference.py` for what they are compared with, `usual.py` for how much normal ones differ, `alerts.py` for what needs someone, `decline.py` for what gets worse from batch to batch, `dashboard.py` for all models on one page, and `server.py` that shows it |
| `cli.py`, `__main__.py` | the command line | |
| `integrations/` | links to other tools. Nothing else may use them | `mlflow.py`, `messages.py` for Slack and email |

In `checks/`, the families don't use each other. Each has a `base.py` with what all of its checks build on, and what several families need is in `shared/`:

| Family | Its question | Files |
|---|---|---|
| `quality/` | Is one table sound? | `columns.py`, `rows.py`, `labels.py`, `strings.py`, `gaps.py`, `extremes.py`, `dates.py`, `fitting.py` for columns that belong together, `links.py` for columns that go together, `leaks.py` for what gives the label away |
| `split.py` | Is a train/test split fair? | |
| `drift/` | Has the data moved? | `schema.py`, `distributions.py`, `multivariate.py`, `categories.py`, `ranges.py`, `spikes.py` for values that became common, `gaps.py`, `links.py` for correlations and predictive power |
| `model/` | How good is the model? | `classification.py`, `probabilities.py`, `regression.py`, `multilabel.py`, `gaps.py` for missing predictions, `segments.py`, `groups.py`, `over_time.py`, `rivals.py` for other models, `inside.py` for the model itself<br>`scoring.py` and `per_row.py` with what several of them need |
| `batch.py` | Did a batch arrive as it should? | |
| `rules.py`, `by_group.py` | Your own rules, and any check once per group | |
| `shared/` | | `heart.py` for models that know their reference by heart, `links.py`, `outside.py`, `statistics.py`, `timeline.py` for rows per day, week or month |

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

GitHub runs the same on every push, on Linux and Windows, with the oldest and the newest versions: `.github/workflows/ci.yml`.

The folders in `tests/` are those of the package, and each file of checks has its own file there. `samples.py` has the made-up data that several tests use, and `runs/` one real export of each version that stored something else than this one.

`test_any_data.py` and `test_any_model.py` are of another kind. They say what has to hold for any data and any model, such as "no pass without a number", and [Hypothesis](https://hypothesis.readthedocs.io) looks for something that breaks it: infinite numbers, lists in a column, a category called "(missing)", batches that come late, a model with an answer for only some of the rows. They try the same few cases every time, so they never fail by chance. After a change to how data or answers are read or judged, let them search for longer:

```bash
pytest tests/test_any_data.py tests/test_any_model.py --hypothesis-profile=thorough     # about 15 minutes
```

## Examples and pictures

`python examples/quickstart.py` writes `report.html` and `trends.html` where you run it. When the look of the reports changes, put new ones in `examples/`, run the notebook again, and record new pictures for `docs/images/`, in the dark theme. The live reports are the files in `examples/`, served by GitHub Pages. The empty file `.nojekyll` tells it to leave them as they are.

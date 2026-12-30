# From release to production

How to let only good models go live, and how to notice when one stops working. The [user guide](GUIDE.md) explains the rest.

- [The idea](#the-idea)
- [Before a release](#before-a-release)
- [Save the reference](#save-the-reference)
- [Check every batch](#check-every-batch)
- [When there is an alert](#when-there-is-an-alert)
- [Late batches, and two jobs at once](#late-batches-and-two-jobs-at-once)
- [Notice what never came](#notice-what-never-came)
- [A live dashboard](#a-live-dashboard)
- [Send alerts to people](#send-alerts-to-people)
- [With MLflow](#with-mlflow)
- [From the command line](#from-the-command-line)
- [Good to know](#good-to-know)

## The idea

| When | You run | It answers |
|---|---|---|
| before a release | `release_suite()` | Can this model go live? |
| once per model | `Reference(...).save(...)` | What will every batch be compared with? |
| for every batch | `Monitor(...).check(batch)` | Does someone have to look? |
| on a schedule | `Monitor(...).overdue()` | Is a batch missing? |
| when you like | `Dashboard(...).serve()` | How are all models doing now? |

The package runs inside the jobs that you have, such as Airflow, GitHub Actions or cron. It needs no server. If you want a page that is always up to date, there is one, too.

## Before a release

```python
report = vm.release_suite().run(test, train, model=model, about={"Model version": "churn 3"})
report.passed                      # True or False
report.to_json("churn-3.json")     # what was checked, with which result, and when
```

`release_suite()` has the checks that say whether the model works on data it hasn't seen: leaks, a fair split, its scores, its weak spots, and whether it beats a simple model. It fails when there are no labels or predictions to judge it by. `about` is what you want to find in the report later.

The limits compare the model with its training data and with a simple model. How good is good enough for you is something only you can say, so [set a limit on the score](GUIDE.md#set-your-own-limits).

## Save the reference

```python
reference = vm.Reference(train, model, every="7D")
reference.save("reference.json.gz")
```

**Say how often a batch will come.** One week never looks like four months. The weather is another one, and so are the sales, although nothing is wrong. With `every`, each week of the training data is checked against all others. That shows how much normal weeks differ, and only more than that counts as a problem. It needs dates and at least four such weeks, better ten or more, and it can take a minute. What a normal score is, it only learns from weeks with at least 30 scored rows, and a prediction for 95% of the rows with a label.

The file holds 10,000 random rows of your training data (`rows=` changes that), what the model said about them, and how much it relies on each feature. Keep it with the model. Then nobody can compare a batch with the wrong data.

**These are real rows.** Treat the file like the data itself. Columns that are no feature and have no role are left out.

If the model knows its training rows by heart, its scores there are too good, and every batch looks worse. Forests and boosted models nearly always do. Take the test data as the reference then, and say so: `vm.Dataset(test_df, ..., trained_on=False)`. Then a drop in quality fails. Without an answer, the checks have to guess: they notice most models that know their reference by heart, and warn instead of failing. Nobody reads the warnings of a job that runs by itself. So `Reference` asks you when you make it, `result.softened` has the names of these checks for every batch, and the messages name them, too.

What you can do, the safest first:

| | A drop in quality |
|---|---|
| rows that the model never saw, with `trained_on=False` | always fails |
| a limit of your own, such as `.expect("f1", vm.gte(0.7))` | always fails below it |
| the training rows, with `trained_on=True` or no answer | only warns when it looks as if the model just knows them by heart: a small tree finds the new rows no harder, and the model still beats it. Otherwise it fails |

## Check every batch

```python
monitor = vm.Monitor("reference.json.gz", model=model, history="runs", every="7D")
result = monitor.check(batch_df)

result.alerts                      # what needs someone now. Often empty
result.report.save_html("report.html")
monitor.save_html("trends.html")   # all batches over time
result.raise_if_alert()            # stops the job
```

- **`batch_df`** is a table with the same columns as the training data. The label may be missing, because it often comes weeks later. Has the batch the columns `prediction` and `proba`? Then you can leave out `model`.
- **`history`** is where the results are kept: numbers and findings, never rows.
- **`every`** is how often a batch comes, such as `"7D"` or `"12h"`. For less than a day, give your dates a time zone, such as `2026-06-01 10:00+02:00`. Without one, a row from ten hours ahead can't be told from one of another place.
- **The date of a batch** is its newest date. If it has none, say it: `monitor.check(batch_df, at="2026-06-01")`. A second check for the same date takes the place of the first one, so a job can safely run twice.

You can use your own checks and limits: `Monitor(..., suite=my_suite)`. Without them, it runs `monitoring_suite()`. Then make the reference with them as well, `Reference(train, model, every="7D", suite=my_suite)`. How much a normal week differs depends on the settings of a check, such as the `threshold` of `FeatureDrift`. What was learned with others is not used, and a warning tells you.

## When there is an alert

With this many checks, one of them fails by chance now and then. So not every failure is an alert:

- **Broken data is an alert at once:** an empty or tiny batch, an old file sent again, a missing column, many new gaps, repeated rows, unknown categories, numbers far out of range. None of these happen by chance. An empty batch is one whatever your suite looks at, because no other check can judge it. If your job may send nothing, add `vm.BatchSize().expect("rows", vm.gte(0))` to your suite.
- **A check that can't run is an alert at once.** When the batch itself explains it, such as a new category that the model can't handle, only that problem is one.
- **Everything else has to fail twice in a row**, such as drift or the score of the model. `after=3` waits longer, and `after=1` doesn't wait.
- **A failure that only warns is an alert when it gets worse.** Some checks give way because of a guess, such as that the model knows the reference by heart (`result.softened`). That explains a score that is as low in every batch, and none that keeps falling. So the first three batches without an alert tell how it is from the start. When it gets worse than that, by as much as would fail otherwise, it counts as a failure, and two of these in a row are an alert. If it should be one in any case after some time, say so: `Monitor(..., escalate=4)`, or `--escalate 4`, opens an alert when the check is beyond its usual limit four times in a row.
- **Drift counts by what the model relies on.** `FeatureDrift` fails when what drifted makes up 30% of that. Drift in a feature that the model hardly uses only gets a warning.
- **An alert is over** when its check was fine twice in a row. Alerts that came at once also end at once. A failure that only warns is not fine, and the count starts again after it. It ends an alert only when it is back to how it was before, and the message says that. If the first batch already failed, nobody knows how it was before. Then the alert stays open until the check keeps to its limit. Take rows that the model never saw as the reference, and it can.
- **No verdict changes nothing.** When a check is skipped, such as a score as long as there are no labels, it goes on where it was with the next batch.

An alert stays open until it is over, also while its check is skipped or was fine only once:

| | Holds |
|---|---|
| `result.alerts` | the checks that failed now, with how often they did since it began |
| `result.pending` | the names of open alerts whose check did not fail now |
| `result.cleared` | the names of those that are over |
| `result.softened` | the names of checks that fail by their usual limit and only warn, because of a guess. Those that got worse are among the alerts instead |
| `result.is_news` | True when an alert is new, or when one is over |

`result.raise_if_alert()` stops the job for the first of them. To stop it until everything is over: `result.raise_if_alert(include_pending=True)`.

### On real data

[examples/flights.py](../examples/flights.py) predicts whether a flight will be late. The model learns from the flights that left New York from January to April 2013, and is then watched for 30 weeks:

| Week | What it says |
|---|---|
| 8 July | Temperatures are higher than any that the model has seen |
| 29 July | They are fine again |
| 2 September | F1 is 0.52, against 0.68 at the start. It stays low until December |
| 9 December | The score is fine again |

In the other 26 weeks, it says nothing. Without `every`, there was an alert in 29 of the 30 weeks.

We also broke one of these weeks in twelve ways. Ten gave an alert, seven of them at once: no rows, only some hours, a missing column, half of the values gone, everything twice, metres for miles, and lower case for upper case. Celsius for Fahrenheit, a missing airport and mixed-up labels took a second week. Kilometres for miles only gave a warning, and weekdays that were off by one went unnoticed.

## Late batches, and two jobs at once

Check batches in the order of their dates. When one comes late, after a batch for a later date, `result.late` is True. Its alerts can still stop the job, but people only hear of what is still open after the latest batch.

Two jobs can use the same folder. The second one waits, and stops with an error after a minute. With another store, such as MLflow, you have to make sure that only one job runs at a time.

Give the history a folder of its own, and one to each model. Runs belong together by the name of the suite and the date of the batch. So with two models in one folder, a batch of the second would take the place of the one that the first had on that day.

When a file in there can't be read, the monitor stops, because an open alert could be in it. The page with all batches only leaves that file out, with a warning.

## Notice what never came

A batch that never arrives can't report itself. Ask on a schedule of its own, such as every morning:

```python
monitor.overdue()     # "The last batch is for 11 Jan 2026. The next one was due on 18 Jan 2026."
```

It returns an empty text when all is well. A batch counts for its date. When that date can't be yet, because somebody made a slip or because the batch predicts a time to come, it counts for the day it was checked.

## A live dashboard

```python
vm.Dashboard("runs").serve()     # http://127.0.0.1:8765
```

Or `validmetrics dashboard --history runs` in a terminal. The page shows every model whose results are in that folder, or in a folder of its own inside it, and looks for new results every 15 seconds. The models that need someone come first.

![The dashboard: two models need someone now, and the first one shows its open alert, its batches and its scores](images/dashboard.png)

For each model, it shows:

- **the open alerts**, since when they are open, and why they matter
- **whether the next batch is late**, when the `Monitor` knows how often one comes (`every=`)
- **one sign per batch**. Click one to see what was found in it
- **the numbers that tell most**, from batch to batch, next to their limit and the reference
- **a link to all numbers over time**, the same page as `monitor.save_html()`

It only reads the results that `Monitor.check` has stored. It checks nothing itself, so the jobs go on as before, and it can start and stop at any time. It holds no rows of your data, but the names of columns and categories. It needs no other package.

**Who can see it?** Only the computer it runs on. `serve(host="0.0.0.0")` or `--host 0.0.0.0` opens it to everybody in your network, without a password. To share it more widely, put it behind a web server that asks for one.

For a page without a server, such as one that a job uploads every hour, `vm.Dashboard("runs").save_html("status.html")` writes it as it is now. In a notebook, `vm.Dashboard("runs")` alone shows it.

[examples/dashboard.py](../examples/dashboard.py) plays three models with made-up data, and a new batch every 20 seconds.

## Send alerts to people

```python
from validmetrics.integrations.messages import to_email, to_slack

to_slack(result, os.environ["SLACK_WEBHOOK"], link="https://example.com/report.html")
to_email(result, "team@example.com", sender="ml@example.com", host="smtp.example.com",
         user="ml", password=os.environ["MAIL_PASSWORD"])
```

Call them after every batch, also when a job runs again. They only send when there is news, so nobody learns to ignore them. `always=True` sends in any case.

When the history is a folder, it also remembers what each channel and each address was told, in files that start with `.delivery-`:

- **A message that didn't get through** gives an error. Send the same result again, or go on: the next batch brings what is still open.
- **Nobody hears the same twice.** A new channel first hears of all that is open.
- **"Fine again" only goes to those who heard of the alert.**

Computers that share a folder need clocks that agree, because the result that was checked last counts. If the last message is dated more than a minute from now, you get a warning, and its date is ignored: no alert waits until that time has come.

The same message can still come twice when a job breaks off right after sending it, when one of these files is damaged, or when the mail server took it for only some of the people. With another store than a folder, such as MLflow, nothing is remembered. Then `result.is_news` decides, so a message that got lost doesn't come again, and a job that runs twice can repeat one.

A message names columns and numbers, but has no rows of your data. The address of a Slack webhook is a secret: whoever has it can post. Keep it out of your code.

For another tool, `result.message()` is the text.

## With MLflow

```bash
pip install "validmetrics[mlflow] @ git+https://github.com/yassinekhallouq25/validmetrics.git"
```

**Let only a model that passed go live.** `release` gives the version the alias `champion` when its report passed. If not, the alias stays where it was, so the old model stays live.

```python
from validmetrics.integrations.mlflow import MlflowRuns, load_reference, log_reference, release

with mlflow.start_run() as run:
    made = mlflow.sklearn.log_model(model, name="model", registered_model_name="churn",
                                    serialization_format="cloudpickle")
    log_reference(vm.Reference(train, model, every="7D"))     # only if people who see the run may see rows

report = vm.release_suite().run(test, train, model=model)
release(report, "churn", made.registered_model_version)     # True when it is the champion now
```

`serialization_format` is there because new versions of MLflow refuse forests and other trees without it. Only load such a model when you trust where it comes from.

The report goes to the run of the model. The tags of the version say whether it passed, and when it was checked.

**Then watch the champion**, with the reference that belongs to it:

```python
champion = mlflow.sklearn.load_model("models:/churn@champion")
monitor = vm.Monitor(load_reference("churn"), model=champion, every="7D",
                     history=MlflowRuns("churn monitoring"))
```

`MlflowRuns` keeps the results in an experiment instead of a folder. That is what you want when the job runs on another machine each time.

To only log a report, use `log_report(report)`. It logs the numbers that have a limit, and not the hundreds of others.

## From the command line

No Python code, and any scheduler can run it. The exit code is 1 when there is an alert.

```bash
validmetrics reference --data test.csv --label churned --datetime signup --trained-on no --every 7D --out reference.json.gz
validmetrics monitor --reference reference.json.gz --current week.csv --history runs --every 7D --html report.html
validmetrics overdue --history runs --every 7D
validmetrics dashboard --history runs
```

Here the predictions come from columns: `--prediction` and `--proba` when you save the reference. Every batch needs the same ones.

As a step in GitHub Actions:

```yaml
- run: validmetrics monitor --reference reference.json.gz --current week.csv --history runs --html report.html
- uses: actions/upload-artifact@v4
  if: always()     # also when there is an alert
  with: {name: report, path: report.html}
```

In Airflow, the same command fits in a `BashOperator`, which fails when there is an alert. The folder `runs` has to be on a disk that stays.

## Good to know

- It checks batches, not single requests. For a live service, save the requests and check them every hour or day.
- `release` compares a model with its training data and with simple models, and not yet with the champion of today. Use `ModelComparison` for that.
- Without labels, it sees drift but not the quality of the model.
- A model that was trained again needs a new reference.

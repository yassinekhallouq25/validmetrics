"""A live dashboard: three models, a new batch every few seconds, and things that go wrong.

Run it:  python examples/dashboard.py

Then open http://127.0.0.1:8765 and watch. The data are made up. In your own work, a job checks one
batch at a time, and ``validmetrics dashboard --history runs`` shows the results.
"""

import tempfile
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

import validmetrics as vm

FEATURES = ["age", "income", "visits", "distance"]
WEEKS = 12  # that are there already when the page opens
PAUSE = 20  # seconds until the next batch


def customers(n, seed, shift=0.0, gaps=0.0, moved=0.0):
    """Rows of one week. ``shift`` moves the income, ``gaps`` loses visits, and with ``moved`` the
    label follows another rule than the one that the model learned."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "age": rng.normal(45, 12, n).clip(18, 90).round(),
            "income": rng.lognormal(10.3 + shift, 0.4, n).round(-2),
            "visits": rng.poisson(6, n).astype(float),
            "distance": rng.exponential(12, n).round(1),
        }
    )
    score = 0.05 * (df["age"] - 45) + 0.35 * (df["visits"] - 6) - 0.05 * (df["distance"] - 12)
    score = score * (1 - moved) + rng.logistic(0, 0.6, n)
    df["churn"] = np.where(score > 0, "yes", "no")
    df["spent"] = (
        20 + 6 * df["visits"] * (1 + moved) + df["income"] / 900 + rng.normal(0, 6, n)
    ).round(2)
    df.loc[rng.random(n) < gaps, "visits"] = np.nan
    return df


def week_of(model, k):
    """What happens to each model in week ``k``."""
    size = dict(n=800, seed=1000 * k + len(model))
    if model == "Churn":
        return customers(**size, moved=0.75 if k >= 10 else 0)
    if model == "Spending":
        return customers(**size, shift=0.05 * max(0, min(k, 16) - 7), gaps=0.12 if k == 9 else 0)
    return customers(**size)


def main():
    folder = Path(tempfile.mkdtemp(prefix="validmetrics-"))
    start = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(weeks=WEEKS)
    train, seen = customers(4000, 1), customers(4000, 2)
    monitors = {}
    for name, label, kind in (
        ("Churn", "churn", HistGradientBoostingClassifier),
        ("Spending", "spent", HistGradientBoostingRegressor),
        ("Churn, new version", "churn", HistGradientBoostingClassifier),
    ):
        model = kind(max_iter=60, random_state=0).fit(train[FEATURES], train[label])
        data = vm.Dataset(seen[[*FEATURES, label]], label=label, trained_on=True)
        reference = vm.Reference(data, model)
        monitors[name] = label, vm.Monitor(reference, model, folder / name, every="7D")

    def check(k):
        for name, (label, monitor) in monitors.items():
            batch = week_of(name, k)[[*FEATURES, label]]
            monitor.check(batch, at=start + pd.Timedelta(weeks=k))

    def go_on():
        for k in range(WEEKS, WEEKS + 1000):
            time.sleep(PAUSE)
            # The weeks to come are played faster than they pass, so the date stays today's.
            for name, (label, monitor) in monitors.items():
                batch = week_of(name, k)[[*FEATURES, label]]
                monitor.check(batch, at=pd.Timestamp.now(tz="UTC"))

    print(f"Checking {WEEKS} weeks of 3 models first, which takes a moment ...")
    for k in range(WEEKS):
        check(k)
    threading.Thread(target=go_on, daemon=True).start()
    vm.Dashboard(folder).serve()


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    main()

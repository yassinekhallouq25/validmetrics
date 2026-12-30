"""Train a churn model on made-up data, validate it, then watch it for eight weeks.

Run it:  python examples/quickstart.py
It writes report.html and trends.html next to where you run it.
"""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

import validmetrics as vm

START = datetime(2026, 5, 4)  # of the time in production


def make_customers(n, start, seed, shift=0.0, days=90):
    """Made-up customers of so many days. ``shift`` moves them away from the training data."""
    rng = np.random.default_rng(seed)
    tenure = rng.gamma(2.2, 14, n).round()
    monthly = rng.normal(62 + 22 * shift, 18, n).clip(9).round(2)
    calls = rng.poisson(1.4 + 1.5 * shift, n)
    plan = rng.choice(["Basic", "Plus", "Pro"], n, p=[0.5 - 0.2 * shift, 0.3, 0.2 + 0.2 * shift])
    region = rng.choice(["North", "South", "East", "West"], n)
    logit = -1.1 - 0.035 * tenure + 0.022 * (monthly - 60) + 0.62 * calls - 0.6 * (plan == "Pro")
    pocket = (region == "West") & (tenure < 20)  # customers the model will struggle with
    logit = np.where(pocket, -logit, logit)
    churned = rng.random(n) < 1 / (1 + np.exp(-logit))
    hours = pd.to_timedelta(rng.integers(0, days * 24, n), unit="h")
    return pd.DataFrame(
        {
            "signup": pd.Timestamp(start) + hours,
            "tenure_months": tenure,
            "monthly_bill": monthly,
            "yearly_bill": (monthly * 12).round(1),
            "support_calls": calls,
            "data_gb": rng.lognormal(2.4, 0.7, n).round(2),
            "plan": plan,
            "region": region,
            "churned": np.where(churned, "yes", "no"),
        }
    )


def make_data():
    train = make_customers(4000, "2026-01-01", seed=1)
    test = make_customers(1800, "2026-03-20", seed=2, shift=0.35)
    rng = np.random.default_rng(3)
    test.loc[rng.random(len(test)) < 0.14, "data_gb"] = np.nan  # a broken join
    test.loc[rng.random(len(test)) < 0.04, "plan"] = "basic "  # a second spelling
    # Repeated rows, and rows leaked from the training data.
    test = pd.concat([test, test.head(30), train.head(25)], ignore_index=True)
    return train, test


def train_model(train):
    X, y = train.drop(columns=["churned", "signup"]), train["churned"]
    codes = (OneHotEncoder(handle_unknown="ignore"), ["plan", "region"])
    forest = RandomForestClassifier(200, min_samples_leaf=8, random_state=0)
    return make_pipeline(make_column_transformer(codes, remainder="passthrough"), forest).fit(X, y)


def main():
    train_df, test_df = make_data()
    model = train_model(train_df)

    roles = dict(label="churned", datetime="signup")
    train = vm.Dataset(train_df, name="Train", trained_on=True, **roles)
    test = vm.Dataset(test_df, name="Test", **roles)

    suite = vm.full_suite()
    # The other limits compare. How many leaving customers you have to find is up to you.
    suite["ClassificationQuality"].expect("recall.yes", vm.gte(0.6))
    report = suite.run(test, train, model=model, positive="yes")
    print(report)
    print("Saved", report.save_html("report.html"))
    twice = test_df[report["DuplicateRows"].rows]  # the rows behind a finding
    print(f"{len(twice)} rows are there twice, such as:\n{twice.head(3).to_string()}")

    print("\nEight weeks in production, in which the customers slowly change:")
    monitor = vm.Monitor(train, model=model, history="runs", every="7D", positive="yes")
    for i in range(8):
        week = START + timedelta(days=7 * i)
        batch = make_customers(900, week, seed=10 + i, shift=0.09 * i, days=7)
        result = monitor.check(batch)
        found = ", ".join(a.name for a in result.alerts) or "no alerts"
        print(f"  week of {week:%d %b}: {found}")
    print("Saved", monitor.save_html("trends.html"))


if __name__ == "__main__":
    main()

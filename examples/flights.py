"""Real data: will a flight arrive late? A model from January to April, watched until December.

Run it:  pip install nycflights13
         python examples/flights.py

All 336,776 flights that left New York City in 2013, with the weather at that hour. The data are
public (CC0). It takes about five minutes and writes flights-release.html and flights-trends.html
next to where you run it.
"""

from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

import validmetrics as vm

WORDS = ["carrier", "origin", "dest", "weekday"]
WEATHER = ["temp", "humid", "wind_speed", "precip", "pressure", "visib"]
# Only what is known before the flight leaves. The delay at departure would give the answer away.
KNOWN = [*WORDS, "sched_dep_time", "distance", *WEATHER, "plane_year", "seats"]


def read(name):
    """One of the tables. Newer Pythons can't import the package, but its files are fine."""
    package = find_spec("nycflights13")
    if package is None:
        raise SystemExit("This needs the data: pip install nycflights13")
    return pd.read_csv(Path(package.origin).parent / "data" / name)


def make_data():
    """One row per flight. ``late`` is empty for those that never arrived."""
    flights, planes, weather = map(read, ("flights.csv.zip", "planes.csv", "weather.csv"))
    hourly = weather.drop_duplicates(["origin", "time_hour"])[["origin", "time_hour", *WEATHER]]
    built = planes[["tailnum", "year", "seats"]].rename(columns={"year": "plane_year"})
    df = flights.merge(hourly, how="left", on=["origin", "time_hour"])
    df = df.merge(built, how="left", on="tailnum")
    df["when"] = pd.to_datetime(df["time_hour"], utc=True)
    df["weekday"] = pd.to_datetime(df[["year", "month", "day"]]).dt.day_name()
    delay = df["arr_delay"]
    df["late"] = np.where(delay.isna(), None, np.where(delay > 15, "yes", "no"))
    return df[["when", *KNOWN, "late"]]


def train_model(df):
    df = df[df["late"].notna()]
    codes = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    trees = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.06, min_samples_leaf=200, class_weight="balanced"
    )
    columns = make_column_transformer((codes, WORDS), remainder="passthrough")
    return make_pipeline(columns, trees.set_params(random_state=0)).fit(df[KNOWN], df["late"])


def main():
    df = make_data()
    train_df = df[df["when"] < "2013-05-01"]
    test_df = df[(df["when"] >= "2013-05-01") & (df["when"] < "2013-06-01")]
    model = train_model(train_df)

    roles = dict(label="late", datetime="when")
    train = vm.Dataset(train_df, name="January to April", trained_on=True, **roles)
    test = vm.Dataset(test_df, name="May", **roles)
    report = vm.release_suite().run(test, train, model=model)
    print(report)
    print("Saved", report.save_html("flights-release.html"))

    print("\nLearning how much a normal week differs ...")
    reference = vm.Reference(train, model, every="7D")
    monitor = vm.Monitor(reference, model=model, history="flight-runs", every="7D")
    for week in pd.date_range("2013-06-03", "2013-12-23", freq="7D", tz="UTC"):
        batch = df[(df["when"] >= week) & (df["when"] < week + pd.Timedelta("7D"))]
        result = monitor.check(batch)
        score = result.report["ClassificationQuality"].metrics["f1"]
        print(f"week of {week:%d %b}, F1 {score:.2f}", end="")
        print(f"\n{result}\n" if result.is_news else "")
    print("Saved", monitor.save_html("flights-trends.html"))


if __name__ == "__main__":
    main()

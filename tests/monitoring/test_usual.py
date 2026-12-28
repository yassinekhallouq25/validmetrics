"""How much a normal batch differs, learned from the reference."""

import gzip
import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import weekly
from validmetrics.monitoring.usual import FEWEST, _rounded, settings_of


def seasons(first, weeks, warmer=0.0, **changes):
    """Weeks in which nothing is wrong. The weather is another one in each, and a is not."""
    every = []
    for w in range(first, first + weeks):
        weather = np.random.default_rng(w).normal(warmer, 2)
        df = weekly(w, 300)
        noise = np.random.default_rng(w + 500).normal(0, 0.3, 300)
        every.append(df.assign(weather=weather + noise, **changes))
    return pd.concat(every, ignore_index=True)


def monitor(tmp_path, every, **settings):
    train = vm.Dataset(seasons(0, 12), "y", datetime="when", name="Train")
    suite = vm.Suite("Monitoring", [vm.FeatureDrift(), vm.MultivariateDrift(), vm.OutOfRange()])
    ref = vm.Reference(train, every=every)
    return vm.Monitor(ref, history=tmp_path / str(every), suite=suite, **settings)


def test_a_week_that_differs_as_much_as_any_other_is_no_alert(tmp_path):
    knows, does_not = (monitor(tmp_path, every) for every in ("7D", None))
    found = {True: [], False: []}
    for w in range(12, 18):
        batch = seasons(w, 1)
        found[True] += knows.check(batch).alerts
        found[False] += does_not.check(batch).alerts
    assert found[True] == [] and found[False]


def test_a_change_of_what_is_usually_stable_still_counts(tmp_path):
    watched = monitor(tmp_path, "7D")
    batch = seasons(12, 1)
    drift = watched.check(batch.assign(a=batch["a"] + 1)).report["FeatureDrift"]
    assert [c.column for c in drift.data["columns"] if c.drift.drifted] == ["a"]
    assert drift.status == "warn"  # one of four features
    hot = watched.check(seasons(13, 1, warmer=40)).report["FeatureDrift"]
    assert "The strongest is weather" in hot.summary


def test_a_reference_remembers_what_is_usual(tmp_path):
    train = vm.Dataset(seasons(0, 6), "y", datetime="when")
    ref = vm.Reference(train, every="7D")
    assert ref.usual["FeatureDrift"]["strength.weather"][1] > 2
    assert "drifted_share" not in ref.usual["FeatureDrift"]  # it would give way twice
    assert vm.Reference.load(ref.save(tmp_path / "r")).usual == ref.usual
    few = vm.Dataset(seasons(0, FEWEST - 1), "y", datetime="when")
    assert vm.Reference(few, every="7D").usual == {}
    assert vm.Reference(train.df, every="7D").usual == {}  # nobody said which column has the dates


def answered(first, weeks):
    """Weeks in which the model is right about nine of ten rows."""
    df = seasons(first, weeks)[["a", "b", "y", "when"]]
    right = np.random.default_rng(first).random(len(df)) < 0.9
    return df.assign(p=df["y"].where(right, 1 - df["y"]))


QUALITY = vm.Suite("Quality", [vm.ClassificationQuality()])


def learned(df, suite=QUALITY):
    train = vm.Dataset(df, "y", prediction="p", datetime="when")
    return vm.Reference(train, every="7D", suite=suite)


@pytest.mark.parametrize("lost", ["y", "p"])
def test_a_week_with_few_answers_is_no_example_of_a_normal_one(lost):
    """Its few rows can have any score, and then no other score would ever be too low."""
    train = answered(0, 8)
    ago = (train["when"].max() - train["when"]) / pd.Timedelta("7D")
    week = train.index[np.floor(ago) == 3]
    normal = learned(train).usual["ClassificationQuality"]["f1"]
    train.loc[week, "p"] = 1 - train["y"]  # wrong, and only five of them can be scored
    train[lost] = train[lost].astype(object)
    train.loc[week[5:], lost] = None
    low, high = learned(train).usual["ClassificationQuality"]["f1"]
    assert 0.8 < low <= high <= 1 and normal[0] == pytest.approx(low, abs=0.05)


def test_rows_without_an_answer_are_never_usual(tmp_path):
    """Half of the rows can't speak for all, however long that has been so."""
    train, batch = answered(0, 8), answered(8, 1)
    train["p"], batch["p"] = (df["p"].where(df.index % 2 == 0) for df in (train, batch))
    loose = vm.ClassificationQuality().expect("prediction_coverage", vm.gte(0.1))
    for suite in (QUALITY, vm.Suite("Quality", [loose])):
        monitor = vm.Monitor(learned(train, suite), history=tmp_path, suite=QUALITY)
        res = monitor.check(batch).report["ClassificationQuality"]
        broken = [c.metric for c in res.conditions if c.status == "warn"]
        assert broken == ["prediction_coverage", "reference_prediction_coverage"]


def test_a_reference_that_does_not_know_says_so(tmp_path):
    train = vm.Dataset(seasons(0, 6), "y", datetime="when")
    with pytest.warns(UserWarning, match='every="7D"'):
        vm.Monitor(vm.Reference(train), history=tmp_path, every="7D")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vm.Monitor(vm.Reference(train, every="7D"), history=tmp_path, every="7D")
        vm.Monitor(vm.Reference(train), history=tmp_path)


def test_what_is_usual_depends_on_the_settings_of_a_check(tmp_path):
    """With a limit five times as high, a normal week uses a fifth of it."""
    train = vm.Dataset(seasons(0, 12), "y", datetime="when")
    own = vm.Suite("Own", [vm.FeatureDrift(threshold=0.5).expect("drifted_features", vm.eq(0))])
    warmer, normal = seasons(13, 1, warmer=8), seasons(14, 1)

    def strengths(ref, folder):
        watched = vm.Monitor(ref, history=tmp_path / folder, suite=own, every="7D")
        found = [watched.check(batch).report["FeatureDrift"] for batch in (warmer, normal)]
        return [r.metrics["strength.weather"] for r in found]

    other = vm.Reference(train, every="7D")
    with pytest.warns(UserWarning, match=r"differs in Feature drift, .*suite=suite\)"):
        too_strict = strengths(other, "a")
    ref = vm.Reference(train, every="7D", suite=own)
    path = ref.save(tmp_path / "ref.json.gz")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        right = strengths(ref, "b")
        assert strengths(path, "c") == right
        vm.Monitor(train, history=tmp_path / "d", suite=own, every="7D")
    assert right[0] > 1 > right[1] and too_strict[0] > right[0]
    assert ref.usual_for(vm.FeatureDrift()) == {} != ref.usual_for(vm.FeatureDrift(threshold=0.5))


def test_settings_are_written_the_same_in_every_session():
    """An object says where it is in memory, which is somewhere else after a restart."""

    def mine(old, new):
        return abs(old.mean() - new.mean())

    def checks(threshold=0.3):
        return [
            vm.GroupBy(vm.FeatureDrift(threshold=threshold), "g"),
            vm.FeatureDrift(method={"num": mine}, threshold=threshold),
            vm.FeatureDrift(method=mine, threshold=threshold),
        ]

    first, again, other = (list(map(settings_of, checks(*t))) for t in ((), (), (0.5,)))
    assert first == again and not any(settings in other for settings in first)
    assert "0x" not in str(first) and "advice" not in str(first)


def test_an_older_file_was_learned_with_the_ready_made_suite(tmp_path):
    ref = vm.Reference(vm.Dataset(seasons(0, 6), "y", datetime="when"), every="7D")
    path = ref.save(tmp_path / "ref.json.gz")
    content = json.loads(gzip.decompress(path.read_bytes()))
    del content["learned"]
    path.write_bytes(gzip.compress(json.dumps(content).encode()))
    back = vm.Reference.load(path)
    assert back.learned == ref.learned and back.usual_for(vm.FeatureDrift()) != {}
    assert back.usual_for(vm.FeatureDrift(method="psi")) == {}


@pytest.mark.parametrize(
    "value, down, up",
    [(0.9998, 0.99, 1.0), (0.596, 0.59, 0.6), (16.5, 16, 17), (0, 0, 0), (0.3, 0.3, 0.3)],
)
def test_no_decimal_decides(value, down, up):
    assert _rounded(value, math.floor) == down and _rounded(value, math.ceil) == up

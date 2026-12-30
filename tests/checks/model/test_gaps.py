"""Rows without a prediction or a probability."""

import numpy as np
import pytest

import validmetrics as vm
from samples import ds, frame


def test_rows_without_a_prediction_are_reported():
    df = frame(1000)
    df["p"] = np.where(df["a"] + df["b"] > 0, "yes", "no")
    df.loc[df["p"] != df["y"], "p"] = None  # no answer for just those it would get wrong
    gone = int(df["p"].isna().sum())
    rep = vm.performance_suite().run(ds(df, prediction="p"))
    missing, quality = rep["MissingPredictions"], rep["ClassificationQuality"]
    assert quality.metrics["f1"] == 1 and f"{gone} rows have no prediction" in quality.summary
    assert missing.status == "fail" and missing.metrics["missing_rows"] == gone
    assert missing.rows.equals(df["p"].isna())
    some = df.assign(p=df["y"]).astype(object)
    some.loc[:9, "p"], some.loc[5:204, "y"] = None, None  # labels often arrive later
    res = vm.MissingPredictions().run(ds(some, prediction="p"))
    assert res.status == "warn" and res.metrics["unlabelled_share"] == 0.2
    assert res.metrics["scored_rows"] == 795 and "200 rows have no label yet, 20% of" in res.summary
    assert [i["value"] for i in res.blocks[0]["items"]] == [1000, 795]
    loose = vm.MissingPredictions().expect("missing_share", vm.lte(0.05))
    assert loose.run(ds(some, prediction="p")).status == "pass"


@pytest.mark.parametrize("word, sure", [("nan", True), ("None", False), (" ", True)])
def test_a_gap_that_became_a_text(word, sure):
    """As ``astype(str)`` makes it. It counts as a class, so nothing else would notice."""
    df = frame(400)
    gone = df["g"] == "x"
    df["p"] = df["y"].mask(gone, word)
    check = vm.MissingPredictions()
    res = check.run(ds(df, prediction="p"))
    assert res.status == "warn" and f'looks like a gap ("{word}")' in res.summary
    assert res.metrics["disguised_rows"] == gone.sum() and res.rows.equals(gone)
    assert res.blocks[-1]["title"] == "Rows without a prediction"
    assert (
        res.metrics["missing_rows"] == 0
        and check.expect("disguised_rows", vm.lte(400)).run(ds(df, prediction="p")).status == "pass"
    )
    real = df.assign(y=df["y"].mask(gone, word.upper()))  # a class of the label is no gap
    assert vm.MissingPredictions().run(ds(real, prediction="p")).metrics["disguised_rows"] == 0
    alone = vm.MissingPredictions().run(vm.Dataset(df.drop(columns="y"), prediction="p"))
    assert (alone.status == "warn") == sure  # without a label, "None" can be the name of a class


def rated(threshold=0.5, digits=6):
    df = frame(1000)
    p = np.random.default_rng(2).random(1000)
    return df.assign(p=np.where(p > threshold, "yes", "no"), q=p.round(digits))


@pytest.mark.parametrize("threshold, digits", [(0.5, 6), (0.12, 6), (0.5, 1), (0.8, 2)])
def test_a_class_that_fits_its_probability(threshold, digits):
    """Whatever threshold you chose, and however the probability was rounded."""
    data = ds(rated(threshold, digits), prediction="p", proba="q")
    res = vm.MissingPredictions().run(data)
    assert res.status == "pass" and res.metrics["contradicting_rows"] == 0


def test_a_class_that_its_probability_speaks_against():
    df = rated()
    df.loc[:49, "p"] = df.loc[950:, "p"].to_numpy()  # from other rows
    res = vm.MissingPredictions().run(ds(df, prediction="p", proba="q"))
    assert res.status == "warn" and 10 <= res.metrics["contradicting_rows"] <= 50
    assert "a class that the probability speaks against" in res.summary
    assert np.flatnonzero(res.rows).max() < 50
    alone = vm.MissingPredictions().run(ds(df, prediction="p"))
    assert "contradicting_rows" not in alone.metrics


def test_the_most_likely_of_several_classes():
    rng = np.random.default_rng(0)
    p, names = rng.dirichlet([0.5] * 3, 600), np.array(["a", "b", "c"])
    df = frame(600).assign(y=rng.choice(names, 600), p=names[p.argmax(axis=1)])
    df[["pa", "pb", "pc"]] = p
    proba = {"a": "pa", "b": "pb", "c": "pc"}
    fine = ds(df, prediction="p", proba=proba)
    assert vm.MissingPredictions().run(fine).metrics["contradicting_rows"] == 0
    wrong = ds(df.assign(p=np.roll(df["p"], 1)), prediction="p", proba=proba)
    assert vm.MissingPredictions().run(wrong).metrics["contradicting_rows"] > 200

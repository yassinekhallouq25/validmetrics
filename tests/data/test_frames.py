"""Texts as numbers, among the other features."""

import numpy as np
import pandas as pd

import validmetrics as vm
from validmetrics.data.frames import Frames

WORDS = ["the", "service", "was", "slow", "but", "food", "came", "warm"]


def reviews(seed, words, columns):
    """Texts with so many words, in a column of each name."""
    rng = np.random.default_rng(seed)
    long = {c: rng.poisson(words, 600) + 3 for c in columns}
    texts = {c: [" ".join(rng.choice(WORDS, n)) for n in long[c]] for c in columns}
    return pd.DataFrame({**texts, "a": rng.normal(size=600), "y": rng.integers(0, 2, 600)})


def test_a_column_that_is_called_like_a_property_of_a_text():
    def data(seed, words):
        df = reviews(seed, words, ["note"])
        df["note: length"] = np.random.default_rng(seed + 9).normal(size=600)
        return vm.Dataset(df.assign(p=df["y"]), "y", prediction="p", text_features="note")

    rep = vm.full_suite().run(data(1, 15), data(2, 5))
    assert rep.counts["error"] == 0, rep
    drift = rep["FeatureDrift"]
    strength = {c: drift.metrics[f"strength.{c}"] for c in ("note: length", "note: text length")}
    assert strength["note: length"] < 1 < strength["note: text length"]
    assert drift.metrics["tested_features"] == 3 and list(drift.features) == ["note"]


def test_a_text_that_is_called_like_a_property_of_another():
    names = ["note", "note: more"]
    now, old = (reviews(seed, 5, names) for seed in (1, 2))
    now["note: more"] = now["note: more"] + " and all of this again"
    sides = (vm.Dataset(df, "y", text_features=names) for df in (now, old))
    res = vm.FeatureDrift().run(*sides)
    assert list(res.features) == ["note: more"] and res.metrics["drifted_features"] == 1


def test_names_that_are_all_taken():
    """Both names that the length of a note could have are those of other columns."""

    def side(seed):
        df = reviews(seed, 8, ["note"])
        rng = np.random.default_rng(seed)
        for c in ("note: length", "note: text length", "note: text 2 words"):
            df[c] = rng.normal(size=600)
        return vm.Dataset(df.assign(p=df["y"]), "y", prediction="p", text_features=["note"])

    now, old = side(1), side(2)
    for sides in ((now, old), (now, None), (now, vm.Dataset(old.df, "y", text_features=["note"]))):
        rep = vm.full_suite().run(*sides)
        assert rep.counts["error"] == 0, rep
        assert "note: text 3 length" in rep.to_html()
        rep.to_json()
    drift = vm.FeatureDrift().run(now, old)
    assert drift.metrics["tested_features"] == 5
    assert "strength.note: text 3 length" in drift.metrics
    table = Frames({"current": now}, {c: now.kind(c) for c in now.features})
    assert table.of().columns.is_unique and table.base("note: text 3 length") == "note"
    assert table.base("note: text length") == "note: text length"

"""The type of a column tells which decimal numbers its probabilities stand for. These are examples,
and ``test_precision`` has what holds for any probabilities."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import BITS, counted_as_yes
from validmetrics.data import Context
from validmetrics.data.mixups import (
    Given,
    as_decimals,
    as_probabilities,
    as_threshold,
    corrected,
    left_over,
)


def test_only_the_type_of_a_column_tells_how_it_was_stored():
    """0.199951171875 is what 0.2 becomes with 16 bits. With 64, it is only a number below 0.2."""
    y = ["yes", "no"] * 60
    p = np.where(np.array(y) == "yes", 0.199951171875, 0.19999)
    data = vm.Dataset(pd.DataFrame({"x": 1.5, "y": y, "p": p}), "y", proba="p", features=["x"])
    quality = vm.ClassificationQuality().expect("f1", vm.gte(0.99)).run(data, threshold=0.2)
    assert quality.status == "fail" and quality.metrics["roc_auc"] == 0
    found = vm.ThresholdExplorer().run(data, threshold=0.2)
    assert found.metrics["best_f1"] == pytest.approx(2 / 3) and "it is 0.000" in found.summary
    assert counted_as_yes(np.array([0.2], dtype="float16"), 0.2)[0].all()


def test_a_row_does_not_depend_on_how_exact_another_one_is():
    def quality(last):
        no = [0.7998046875] * 60 + [0.875] * 60 + [last]
        df = pd.DataFrame({"x": 1.5, "y": ["yes"] * 60 + ["no"] * 60 + ["yes"], "n": no})
        df["p"] = [np.nan] * 120 + [1 - last]
        data = vm.Dataset(df, "y", proba={"no": "n", "yes": "p"}, features=["x"])
        return vm.ClassificationQuality().run(data, threshold=0.2001).metrics["f1"]

    assert quality(0.5) == quality(0.51) == 1


def test_every_number_with_16_bits_is_the_one_that_numpy_prints():
    p = np.arange(0x3C01, dtype=np.uint16).view(np.float16)  # all from 0 to 1
    assert p[0] == 0 and p[-1] == 1
    v = as_decimals(p.astype(float), p.dtype)
    assert v.tolist() == [float(str(k)) for k in p]
    assert (v.astype(p.dtype) == p).all() and (np.diff(v) > 0).all()


@pytest.mark.parametrize("bits", BITS)
def test_a_threshold_reaches_the_number_that_is_printed(bits):
    """0.01563 is 0.015625 with 16 bits. 0.0000107979295 has more than 12 decimals."""
    for v in (0.01563, 1.07979295e-05 if bits != "float16" else 1.08e-05):
        p = np.array([v, v / 2, v] * 20, dtype=bits)
        assert counted_as_yes(p, v)[0].tolist() == [True, False, True] * 20


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("value, classes", [(0.3, 3), (0.1, 9), (0.33, 3), (0.14, 7), (0.333, 3)])
def test_rounded_rows_are_accepted_with_any_type(bits, value, classes):
    names = {str(k): f"p{k}" for k in range(classes)}
    p = np.full((120, classes), value, dtype=bits)
    table = pd.DataFrame(p, columns=[*names.values()]).assign(y=np.resize([*names], 120))
    found = vm.Calibration().run(vm.Dataset(table, "y", proba=names, features=[]))
    assert found.metrics["rebuilt_probas"] == 120
    assert corrected(Given.of(p))[0] == pytest.approx(1 / classes, abs=1e-9)
    table.iloc[:, : classes // 2 + 1] = np.array(0, dtype=bits)  # too few are left to make 1
    with pytest.raises(ValueError, match="120 of 120 rows don't add up to 1"):
        vm.Calibration().run(vm.Dataset(table, "y", proba=names, features=[]))


@pytest.mark.parametrize("bits", BITS)
def test_a_row_rounded_to_nothing_is_judged_alike(bits):
    """With one decimal, 20 classes with just under 0.05 each are all 0."""
    p = np.zeros((20, 20), dtype=bits)
    p[1:, :10] = 0.1
    assert np.isfinite(corrected(as_probabilities(Given.of(p), "p"))[0]).all()


def test_a_number_just_below_1_leaves_something():
    p = np.array([0.9999999999999999, 0.9999999999999994, 1.0, 0.8, 0.66])
    assert left_over(p).tolist() == [1e-16, 6e-16, 0.0, 0.2, 0.34]
    y = ["yes", "no"] * 20
    df = pd.DataFrame({"y": y, "n": np.where(np.array(y) == "yes", p[0], 1.0), "p": np.nan})
    data = vm.Dataset(df, "y", proba={"no": "n", "yes": "p"}, features=[])
    found = vm.ClassificationQuality().run(data, threshold=1e-16, positive="yes").metrics
    assert found["f1.yes"] == found["roc_auc"] == 1


@pytest.mark.parametrize("bits", BITS)
def test_each_column_keeps_its_own_type(bits):
    """Side by side, NumPy makes one type of all columns."""
    df = pd.DataFrame({"a": np.array([0.8, 0.3], dtype=bits), "b": [0.2, 0.7]})
    many = Given.of(df)
    assert many.stored == (np.dtype(bits), np.dtype(float))
    assert [v.dtype for v in many.columns()] == [np.dtype(bits), np.dtype(float)]
    assert many.pick([1, 0]).stored == many.stored[::-1]
    assert Given.of(df[["a"]].to_numpy()).stored == (np.dtype(bits),)
    ways = [df["a"].astype(pd.SparseDtype(bits, 0.0))]
    if bits != "float16":
        ways.append(df["a"].astype(bits.capitalize()))  # that of pandas, with gaps of its own
    for column in ways:
        table = pd.DataFrame({"y": ["yes", "no"] * 20, "n": pd.concat([column] * 20).values})
        table["p"] = np.nan
        data = vm.Dataset(table, "y", proba={"no": "n", "yes": "p"}, features=[])
        assert vm.ClassificationQuality().run(data, threshold=0.7).metrics["recall.no"] == 0
        assert vm.ClassificationQuality().run(data, threshold=0.2).metrics["recall.yes"] == 1


def test_only_columns_with_16_bits_get_their_room():
    logits = np.random.default_rng(0).normal(size=(500, 10)) * 3
    p = (np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)).astype("float16")
    assert (np.abs(p.astype(float).sum(axis=1) - 1) > 1e-5).any()
    names = {str(k): f"p{k}" for k in range(10)}
    table = pd.DataFrame(p, columns=[*names.values()]).assign(y=np.resize([*names], 500))
    found = vm.Calibration().run(vm.Dataset(table, "y", proba=names, features=[]))
    assert found.metrics["rebuilt_probas"] > 0
    wide = table.astype(dict.fromkeys(names.values(), float))
    with pytest.raises(ValueError, match="or divide each row by its sum"):
        vm.Calibration().run(vm.Dataset(wide, "y", proba=names, features=[]))


def test_a_short_threshold_is_a_decimal_number_too():
    for kind in (np.float16, np.float32):
        assert as_threshold(kind(0.3)) == 0.3
        assert counted_as_yes(np.array([0.3], dtype=kind), kind(0.3))[0].all()
        assert counted_as_yes(np.array([0.3]), kind(0.3))[0].all()
    assert as_threshold(0.3) == 0.3 and as_threshold(None) is None and as_threshold(1) == 1


@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("classes", [2, 3])
def test_a_saved_reference_keeps_the_type(tmp_path, bits, classes):
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(classes), 300).round(2)
    p[:, -1] = (1 - p[:, :-1].sum(axis=1)).round(2)
    names = list("abc"[:classes])
    table = pd.DataFrame(p.astype(bits), columns=[f"p{c}" for c in names])
    table = table.assign(x=rng.normal(size=300), y=rng.choice(names, 300))

    class Known:
        classes_ = np.array(names)

        def predict_proba(self, X):
            return table.loc[X.index, [f"p{c}" for c in names]].to_numpy()

        def predict(self, X):
            return self.classes_[self.predict_proba(X).argmax(axis=1)]

    setting = np.float32(0.7) if classes == 2 else None
    data = vm.Dataset(table, "y", features=["x"], trained_on=False)
    live = vm.Reference(data, Known(), threshold=setting)
    live.save(tmp_path / "reference.gz")
    kept = vm.Reference.load(tmp_path / "reference.gz")
    assert kept.threshold == live.threshold == (0.7 if classes == 2 else None)
    found = [
        Context.of(r.dataset, None, None, 0, r.positive, r.threshold).predictions.raw()
        for r in (live, kept)
    ]
    own = Context.of(data, None, Known(), 0, None, setting).predictions.raw()
    for pred, proba in found:
        assert (pred == own[0]).all() and (proba == own[1]).all()

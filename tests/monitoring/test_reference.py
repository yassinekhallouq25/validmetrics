"""What is saved beside a model, and whether it comes back the same."""

import gzip
import json

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame, frame01


def test_reference_keeps_what_a_batch_needs(tmp_path, model):
    df = frame01(2000).assign(id=range(2000), note="x")
    data = vm.Dataset(df, "y", index="id", features=["a", "b", "c"], name="Train")
    ref = vm.Reference(data, model, rows=500)
    assert len(ref.dataset) == 500 and ref.rows == 2000
    assert ref.positive == "1" and ref.ignored == ["note"] and "note" not in ref.dataset.df
    assert set(ref.importance) == {"a", "b"} and sum(ref.importance.values()) == pytest.approx(1)
    back = vm.Reference.load(ref.save(tmp_path / "ref.json.gz"))
    pd.testing.assert_frame_equal(back.dataset.df, ref.dataset.df)
    assert {k: v for k, v in vars(back).items() if k != "dataset"} == {
        k: v for k, v in vars(ref).items() if k != "dataset"
    }
    ours, theirs = (
        {k: v for k, v in vars(r.dataset).items() if k not in ("df", "given")} for r in (ref, back)
    )
    assert ours == theirs


class Partly:
    """A model that has no answer for the group x."""

    classes_ = ["no", "yes"]

    def __init__(self, lost=slice(None)):
        self.lost = lost  # the probabilities that are missing there

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-X["a"] - X["b"]))
        both = np.column_stack([1 - p, p])
        both[X["g"] == "x", self.lost] = np.nan
        return both

    def predict(self, X):
        said = np.where(X["a"] + X["b"] > 0, "yes", "no").astype(object)
        return np.where(X["g"] == "x", None, said)


@pytest.mark.parametrize("threshold", [None, 0.5])
@pytest.mark.parametrize("lost", [slice(None), 0, 1])
def test_a_row_without_an_answer_stays_one(threshold, lost):
    """As a class of its own, it makes the scores before look so bad that a drop goes unnoticed."""
    old, new, model = ds(frame(1000, seed=1)), ds(frame(400, seed=2)), Partly(lost)
    kept = vm.Reference(old, model, threshold=threshold).dataset
    said = kept.df[kept.prediction]
    # Of two probabilities, one tells the other. But this model has no class of its own there.
    gone = (old.df["g"] == "x") & (threshold is None or lost == slice(None))
    assert {*said.dropna()} == {"no", "yes"} and said.isna().equals(gone)
    suite = vm.Suite("Now and then", [vm.ClassificationQuality(), vm.PredictionDrift()])
    direct, saved = (suite.run(new, r, model, threshold=threshold) for r in (old, kept))
    assert [r.metrics for r in direct.results] == [r.metrics for r in saved.results]


def test_any_kind_of_column_survives(tmp_path):
    df = pd.DataFrame(
        {
            "int": [1, 2, 3],
            "float": [0.1, np.nan, 1e-300],
            "bool": [True, False, True],
            "nullable": pd.array([1, None, 3], dtype="Int64"),
            "mixed": [1, "1", None],
            "words": ["été", None, "a\nb"],
            "cat": pd.Categorical(["u", None, "v"]),
            "days": pd.Categorical(pd.to_datetime(["2026-01-01", None, "2026-03-01"])),
            "coarse": np.array([0.1, np.nan, 2], dtype="float32"),
            "day": pd.to_datetime(["2026-01-01", None, "2026-03-01"]),
            "zone": pd.to_datetime(["2026-01-01", None, "2026-07-01"]).tz_localize("Europe/Paris"),
            7: [1.0, 2.0, 3.0],
        }
    )
    back = vm.Reference.load(vm.Reference(df).save(tmp_path / "r")).dataset.df
    assert list(back.columns) == list(df.columns)
    for c in df:
        assert back[c].isna().equals(df[c].isna()), c
        assert [*back[c].dropna()] == [*df[c].dropna()], c
        assert back[c].dtype.kind == df[c].dtype.kind, c
    assert [type(v) for v in back["mixed"][:2]] == [int, str]


@pytest.mark.parametrize("zone", [None, "Europe/Paris"])
@pytest.mark.parametrize("step", ["250ms", "333333us", "333333333ns"])
def test_dates_with_parts_of_a_second_survive(tmp_path, step, zone):
    """Most of them have some, and a few fall on a whole second."""
    when = pd.Series(pd.date_range("2026-03-29", periods=200, freq=step, tz=zone))
    when[7] = None
    df = frame01(200).assign(when=when)
    path = vm.Reference(vm.Dataset(df, "y", datetime="when")).save(tmp_path / "r")
    back = vm.Reference.load(path).dataset.df["when"]
    assert back.isna().equals(when.isna()) and (back == when)[when.notna()].all()
    assert str(back.dt.tz) == str(when.dt.tz)
    assert vm.Monitor(path, history=tmp_path / "runs").check(df).report.counts["error"] == 0


@pytest.mark.parametrize("kind", ["str", "a type of tomorrow"])
def test_a_type_that_only_a_newer_pandas_knows(tmp_path, kind):
    """The words of pandas 3 have a type of their own. To an older one, a gap became 'None'."""
    path = vm.Reference(pd.DataFrame({"city": ["Rome", None] * 9})).save(tmp_path / "r")
    content = json.loads(gzip.decompress(path.read_bytes()))
    content["columns"][0]["type"] = kind
    path.write_bytes(gzip.compress(json.dumps(content).encode()))
    back = vm.Reference.load(path).dataset.df["city"]
    assert back.isna().tolist() == [False, True] * 9 and set(back.dropna()) == {"Rome"}


def test_reference_says_what_it_cannot_do(tmp_path, model):
    with pytest.raises(ValueError, match=r"can't keep \[1\]. Leave its column out .*: \"a\""):
        vm.Reference(pd.DataFrame({"a": [[1], [2]]})).save(tmp_path / "r")
    taken = vm.Dataset(frame01(300).assign(prediction=1.0), "y")
    with pytest.raises(ValueError, match="already"):
        vm.Reference(taken, model)
    (tmp_path / "text").write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="no saved reference"):
        vm.Reference.load(tmp_path / "text")
    path = vm.Reference(frame01(50)).save(tmp_path / "r")
    content = json.loads(gzip.decompress(path.read_bytes()))
    path.write_bytes(gzip.compress(json.dumps({**content, "schema_version": 99}).encode()))
    with pytest.raises(ValueError, match="newer"):
        vm.Reference.load(path)


def test_a_batch_gets_the_roles_of_the_reference(model):
    data = vm.Dataset(frame01(400).assign(id=range(400)), "y", index="id")
    ref = vm.Reference(data, model)
    batch = frame01(50)[["c", "b", "a"]].assign(id=range(50), extra=1)
    like = ref.like(batch)
    assert like.label is None and like.index == "id" and like.prediction is None
    assert like.features == ["a", "b", "c", "extra"]
    assert like.inputs == ["a", "b", "c"]  # what the model knows, in its order
    stored = ref.like(batch.assign(prediction=1, proba=0.5))
    assert (stored.prediction, stored.proba) == ("prediction", "proba")
    assert ref.like(like) is like

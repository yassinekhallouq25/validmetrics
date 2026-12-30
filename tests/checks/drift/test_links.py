"""Features that no longer move together, or no longer predict the label."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame


def test_changed_relations():
    cur, ref = frame(seed=1), frame(seed=2)
    for d in (cur, ref):
        d["twin"] = d["a"] + np.random.default_rng(0).normal(0, 0.3, len(d))
    for check in (vm.CorrelationChange, vm.PowerChange):
        assert check().run(ds(cur), ds(ref)).status == "pass", check
    cur["twin"] = cur["twin"].sample(frac=1, random_state=0).to_numpy()  # a broken join
    links = vm.CorrelationChange().run(ds(cur), ds(ref))
    assert links.status == "warn" and "twin" in links.features
    grid = links.blocks[0]
    i, j = (grid["rows"].index(c) for c in ("a", "twin"))
    assert [i, j] in grid["marks"] and grid["values"][i][j] < -0.8
    assert grid["details"][i][j].startswith("0.9") and " before, " in grid["details"][i][j]
    assert len(grid["pairs"]["current"]["twin"]) == len(grid["pairs"]["reference"]["twin"]) == 300
    power = vm.PowerChange().run(ds(cur), ds(ref))
    assert "tells the opposite of before" in power.blocks[0]["note"]
    assert power.status == "warn" and list(power.features) == ["twin"]


def test_a_feature_that_is_called_the_label():
    """It was no feature any more, because the label itself is in there under that name."""
    cur, ref = frame(seed=1), frame(seed=2)
    for d, sign in ((cur, -1), (ref, 1)):
        d["the label"] = sign * d["a"] + d["b"] / 9
    res = vm.CorrelationChange().run(ds(cur), ds(ref))
    assert res.status == "warn" and "the label" in res.features and "a" in res.features
    assert "the label (2)" in res.blocks[0]["rows"]


def test_a_correlation_needs_rows_that_vary():
    """A few rows can line up by chance: rare ones, or the only ones where both have a value."""
    cur, ref = frame(300, seed=1), frame(300, seed=2)
    for d, second, gaps in ((ref, slice(0, 2), "a"), (cur, slice(3, 5), "b")):
        d["one"], d["other"] = 0.0, 0.0
        d.loc[0:2, "one"] = 1.0
        d.loc[second, "other"] = 1.0
        d["gaps"] = d[gaps].where(d.index < 25)
    assert ref["one"].corr(ref["other"]) > 0.99 and cur["one"].corr(cur["other"]) < 0
    assert ref["a"].corr(ref["gaps"]) > 0.99 and cur["a"].corr(cur["gaps"]) < 0.5
    res = vm.CorrelationChange().run(ds(cur), ds(ref))
    assert res.status == "pass" and res.metrics["max_link_change"] > 1


def test_correlations_that_can_not_be_compared():
    """Two columns that are never there in the same row have no correlation. It didn't stay."""
    cur, ref = frame(400, seed=1), frame(400, seed=2)
    for d in (cur, ref):
        d["twin"] = d["a"] * 2
    cur["a"], cur["twin"] = cur["a"].where(cur.index < 200), cur["twin"].where(cur.index >= 200)
    pair = [ds(d, features=["a", "twin"], label=None) for d in (cur, ref)]
    res = vm.CorrelationChange().run(*pair)
    assert res.status == "skip"
    assert res.summary == "No pair to check: a and twin (too few rows have both)"
    res = vm.CorrelationChange().run(ds(cur), ds(ref))  # the others stayed as they were
    assert res.status == "pass" and list(res.left_out) == ["a and twin"]
    assert res.metrics["coverage"] == pytest.approx(9 / 10)  # five columns with the label
    few = vm.CorrelationChange(max_columns=2).run(ds(cur), ds(ref))
    assert few.left_out["g"] == "only the first 2 are" and few.metrics["coverage"] == 0.3


def batch(n, seed, limit=1.9):
    """Two features that can be missing together, two that tell the label, and a label that is yes
    in 4% of the rows. ``limit`` is where that starts."""
    rng = np.random.default_rng(seed)
    x, gone = rng.normal(size=n), rng.random(n) < 0.02
    phone, mail = (np.where(gone, None, rng.choice(["a", "b"], n)) for _ in "ab")
    df = pd.DataFrame({"x": x, "twin": x + rng.normal(0, 0.3, n), "phone": phone, "mail": mail})
    return df.assign(y=np.where(x + rng.normal(0, 0.4, n) > limit, "yes", "no"))


def test_a_small_batch_is_not_like_a_large_reference():
    """It can lack the few rows that link two columns, and a tree can't learn a class from three."""
    ref = ds(batch(5000, 99))
    for check, most in ((vm.CorrelationChange(), 1), (vm.PowerChange(), 1)):
        alarms = sum(check.run(ds(batch(120, seed)), ref).status == "warn" for seed in range(12))
        assert alarms <= most, check.id
    broken = batch(120, 1)
    broken["twin"] = broken["twin"].sample(frac=1, random_state=0).to_numpy()
    res = vm.CorrelationChange().run(ds(broken), ref)
    assert res.status == "warn" and set(res.features) == {"x", "twin"}
    lost = batch(600, 2, limit=0.9)
    lost["x"] = np.random.default_rng(3).normal(size=600)
    res = vm.PowerChange().run(ds(lost), ds(batch(5000, 98, limit=0.9)))
    assert res.status == "warn" and set(res.features) == {"x"}


def test_a_pass_that_could_not_see_a_change_says_so():
    ref = ds(batch(5000, 98, limit=0.9))
    few, many = (vm.PowerChange().run(ds(batch(n, 1, limit=0.9)), ref) for n in (120, 4000))
    assert few.status == many.status == "pass" and not many.weak
    assert "only a change of" in few.weak and few.weak in few.summary


@pytest.mark.parametrize("task", ["classes", "amounts"])
def test_a_link_that_turned_around(task):
    """It tells as much as before, so its strength shows nothing."""
    cur, ref = frame(seed=1), frame(seed=2)
    if task == "amounts":
        cur, ref = (d.assign(y=d["a"] + d["b"]) for d in (cur, ref))
    assert vm.PowerChange().run(ds(cur), ds(ref)).metrics["turned_features"] == 0
    res = vm.PowerChange().run(ds(cur.assign(a=-cur["a"])), ds(ref))
    assert res.status == "warn" and res.metrics["turned_features"] == 1
    assert list(res.features) == ["a"] and "turned around for a." in res.summary

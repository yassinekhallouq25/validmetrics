"""Kinds of rows where the model does worse."""

import re

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import block, ds, frame01
from validmetrics.calc.counts import name_of_rest


def test_weak_segment_is_found_and_noise_is_not():
    rng = np.random.default_rng(0)
    d = pd.DataFrame(
        {
            "x": rng.uniform(0, 1, 6000),
            "z": rng.normal(size=6000),
            "g": rng.choice(list("pqrs"), 6000),
        }
    )
    d["y"] = rng.integers(0, 2, 6000)
    wrong = rng.random(6000) < np.where((d["x"] > 0.8) & (d["g"] == "q"), 0.6, 0.1)
    uneven = d.assign(p=np.where(wrong, 1 - d["y"], d["y"]))
    bad = vm.WeakSegments(min_share=0.03).run(ds(uneven, prediction="p"))
    assert bad.status == "warn" and "q" in bad.summary and "x" in bad.summary
    around = bad.blocks[1]["items"][0]["blocks"][0]
    assert around["type"] == "matrix" and around["marks"]
    inside = {tuple(m) for m in np.asarray(around["marks"]).tolist()}
    shades = {(i, j): v for i, row in enumerate(around["values"]) for j, v in enumerate(row)}
    assert max(shades[m] for m in inside) < min(v for m, v in shades.items() if m not in inside)
    even = d.assign(p=np.where(rng.random(6000) < 0.15, 1 - d["y"], d["y"]))
    assert vm.WeakSegments().run(ds(even, prediction="p")).status == "pass"


def test_a_segment_in_a_narrow_range():
    """All latitudes of a city are the same in three digits."""
    rng = np.random.default_rng(0)
    df = frame01(3000, seed=1).assign(lat=48.80 + rng.random(3000) / 10)
    far = df["lat"] > 48.875
    df["pred"] = np.where(far, rng.integers(0, 2, 3000), df["y"])
    checks = [vm.WeakSegments(), vm.SegmentHeatmap(), vm.GroupFairness("lat")]
    rep = vm.Suite("Where", checks).run(ds(df, prediction="pred"))
    assert rep.counts["error"] == 0, rep
    start = re.search(r"lat is \w+ ([\d.]+)", rep["WeakSegments"].summary).group(1)
    assert float(start) == pytest.approx(48.875, abs=0.003)
    names = {item["label"] for item in rep["GroupFairness.lat"].blocks[0]["items"]}
    assert len(names) == 10 and all(len({*name.split(" to ")}) == 2 for name in names), names


def test_a_category_can_have_the_name_of_the_rest():
    rng = np.random.default_rng(0)
    kinds = [*"abcdefghijklmnop", "(other)", "(other)", "(missing)"]
    df = frame01(3000, seed=1).assign(kind=rng.choice(kinds, 3000))
    df["pred"] = np.where(df["kind"] == "(other)", rng.integers(0, 2, 3000), df["y"])
    rep = vm.Suite("Where", [vm.WeakSegments(), vm.SegmentHeatmap(), vm.GroupFairness("kind")])
    rep = rep.run(ds(df, prediction="pred"))
    assert rep.counts["error"] == 0, rep
    assert "where kind is (other)" in rep["WeakSegments"].summary
    page = rep.features["kind"]
    assert page["data"]["labels"][-1] == "(others)" and "(others)" not in page["label"]["labels"]
    assert "(other)" in page["label"]["labels"]
    assert name_of_rest(["a"]) == "(other)" and name_of_rest(["(other)"]) == "(others)"


def test_cost_replaces_the_score():
    """Missing a 1 costs the amount of that row. Everything else is free."""

    def cost(true, said, rows):
        return np.where((true == 1) & (said == 0), rows["amount"], 0)

    rng = np.random.default_rng(0)
    n = 6000
    df = pd.DataFrame({"a": rng.normal(size=n), "g": rng.choice(["u", "v"], n)})
    df["amount"] = np.where(df["g"] == "v", 100, 1)
    df["y"] = rng.integers(0, 2, n)
    df["p"] = np.where(rng.random(n) < 0.2, 1 - df["y"], df["y"])  # equally often wrong
    df["when"] = pd.date_range("2026-01-01", periods=n, freq="h")
    data = ds(df, features=["a", "g"], prediction="p", datetime="when")
    costs = cost(df["y"], df["p"], df)

    assert vm.WeakSegments().run(data).status == "pass"
    weak = vm.WeakSegments(cost=cost).run(data)
    assert weak.status == "warn" and "g is v" in weak.summary
    assert weak.metrics["overall"] == pytest.approx(costs.mean())
    assert vm.GroupFairness("g").run(data).status == "pass"
    unfair = vm.GroupFairness("g", cost=cost).run(data)
    assert unfair.status == "fail"
    assert unfair.blocks[0]["items"][0]["value"] == pytest.approx(costs[df["g"] == "u"].mean())
    grid = vm.SegmentHeatmap("a", "g", cost=cost).run(data)
    assert grid.summary.startswith("Average cost is weakest") and "g is v" in grid.summary
    assert "Average cost" in vm.QualityOverTime(cost=cost).run(data).summary
    for wrong in (lambda t, p, rows: 1, lambda t, p, rows: -np.ones(len(t))):
        res = vm.WeakSegments(cost=wrong).run(data)
        assert res.status == "error" and "one number for each row" in res.summary


def test_how_the_rows_are_dealt_out_does_not_decide():
    """Each half of the rows finds segments that the other half measures. With a single search, one
    in three seeds missed this one."""
    rng, n = np.random.default_rng(3), 1500
    df = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    df["shop"] = rng.choice(list("uvwxyz"), n)
    weak = (df["shop"] == "u") & (df["a"] > -0.5)
    df["y"] = rng.integers(0, 2, n)
    df["p"] = np.where(rng.random(n) < np.where(weak, 0.55, 0.2), 1 - df["y"], df["y"])
    data = ds(df, prediction="p")
    found = [vm.WeakSegments().run(data, seed=seed) for seed in range(12)]
    assert sum(res.status == "warn" for res in found) >= 11
    for res in found:
        assert res.metrics["overall"] == pytest.approx((df["y"] == df["p"]).mean())


def test_a_part_of_a_weak_group_adds_nothing():
    """The model is weak in all of shop u. That it did worst where x is large there is luck."""
    rng, n = np.random.default_rng(0), 4000
    df = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    df["shop"] = rng.choice(list("uvw"), n)
    df["y"] = rng.integers(0, 2, n)
    df["p"] = np.where(rng.random(n) < np.where(df["shop"] == "u", 0.5, 0.1), 1 - df["y"], df["y"])
    found = [vm.WeakSegments().run(ds(df, prediction="p"), seed=seed) for seed in range(10)]
    rules = [[r[0] for r in block(res, "Segment sizes")["rows"]] for res in found]
    assert all(res.status == "warn" for res in found) and rules.count(["shop is u"]) >= 6


def test_whole_numbers_have_whole_limits():
    rng, n = np.random.default_rng(0), 4000
    df = pd.DataFrame({"year": rng.integers(1950, 2025, n), "y": rng.integers(0, 2, n)})
    old, mid = df["year"] <= 1977, df["year"].between(1980, 1990)
    for weak, said in ((old, "at most 1977"), (mid, "from 1980 to 1990")):
        df["p"] = np.where(rng.random(n) < np.where(weak, 0.5, 0.05), 1 - df["y"], df["y"])
        assert f"where year is {said}," in vm.WeakSegments().run(ds(df, prediction="p")).summary


def test_a_search_in_some_features_says_so():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(600, 9)), columns=list("abcdefghi"))
    df["y"], df["p"] = rng.integers(0, 2, 600), rng.integers(0, 2, 600)
    note = "Searched in the 6 features that errors depend on most."
    assert note in vm.WeakSegments().run(ds(df, prediction="p")).summary
    assert note not in vm.WeakSegments(max_features=9).run(ds(df, prediction="p")).summary


@pytest.mark.parametrize(
    "odd, said",
    [
        ([None], "x is missing"),
        ([np.inf, -np.inf], "x is no finite number"),
        ([None, np.inf], "x is missing or no finite number"),
    ],
)
def test_rows_without_a_finite_number_are_called_what_they_are(odd, said):
    n = 2000
    df = pd.DataFrame({"x": np.random.default_rng(0).normal(size=n), "y": ["a", "b"] * (n // 2)})
    here = np.arange(n) % 5 == 0
    df.loc[here, "x"] = np.resize(np.array(odd, dtype=float), here.sum())
    df["p"] = np.where(here, "a", df["y"])
    res = vm.WeakSegments().run(ds(df, prediction="p"))
    assert f"where {said}," in res.summary
    names = {i["label"] for i in res.blocks[1]["items"][0]["blocks"][0]["items"] if i.get("flag")}
    assert names == {
        "(missing)" if v is None else "infinity" if v > 0 else "-infinity" for v in odd
    }


def test_larger_errors_on_larger_amounts_are_usual():
    """Predictions that are off by 10% everywhere are no worse for expensive houses."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"size": rng.lognormal(4, 0.8, 3000), "g": rng.choice(list("xyz"), 3000)})
    df["y"] = 50 * df["size"]
    df["p"] = df["y"] * rng.normal(1, 0.1, 3000)

    def found(data):
        data = vm.Dataset(data, "y", prediction="p", features=["size", "g"], task="regression")
        return vm.WeakSegments().run(data)

    assert found(df).status == "pass"
    assert found(df.assign(y=-df["y"], p=-df["p"])).status == "pass"  # nor for costs below zero
    bad = df.assign(p=df["p"].where(df["g"] != "x", df["y"] + 3 * (df["p"] - df["y"])))
    res = found(bad)
    assert res.status == "warn" and "g" in res.features


def test_a_column_of_names_hides_nothing():
    """Each name has one row, so its average error seemed to explain all of them."""
    df = frame01(4000).assign(name=[f"Person {i}" for i in range(4000)])
    bad = (df["c"] == "x") & (np.random.default_rng(3).random(4000) < 0.4)
    df["p"] = np.where(bad, 1 - df["y"], df["y"])
    for data in (df.drop(columns="name"), df):
        res = vm.WeakSegments().run(ds(data, prediction="p", task="classification"))
        assert res.status in ("warn", "fail") and "c is x" in res.summary


def test_a_group_that_is_hardly_worse():
    """The sentence starts with the good news, and gives no error that is lower than the average."""
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"x": rng.uniform(0, 1, 6000), "z": rng.normal(size=6000)})
    d["y"] = np.where(d["x"] > 0.5, 1000.0, 10.0)
    noise = rng.normal(size=6000) * np.where(d["x"] > 0.5, 10, 1)
    for slack, seen in ((1.0, False), (0.8, True)):
        p = d["y"] + noise * np.where(d["z"] > 0.5, 1.0, slack)
        res = vm.WeakSegments().run(ds(d.assign(p=p), prediction="p", task="regression"))
        assert res.status == "pass" and res.summary.startswith("No segment is")
        said = re.search(r"error is ([\d.]+) where .* against ([\d.]+) in all", res.summary)
        assert (said is not None) == seen, res.summary
        assert not said or float(said[1]) > float(said[2])

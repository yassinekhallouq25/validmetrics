"""Suites: what is in them, and what they do with their checks."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import frame01, pair01


def test_healthy_data_passes_everything(model):
    cur, ref = pair01()
    rep = vm.full_suite().run(cur, ref, model=model)
    assert rep.passed, rep
    assert rep.counts["error"] == 0 and rep.counts["warn"] == 0, rep


def test_text_and_awkward_columns():
    n = 300
    rng = np.random.default_rng(0)

    def note(i, words):
        return " ".join(rng.choice(["lorem", "ipsum", "dolor", "amet"], words)) + str(i)

    def make(words):
        return pd.DataFrame(
            {
                "note": [note(i, words) for i in range(n)],
                "empty": [None] * n,
                "flag": rng.random(n) > 0.5,
                5: rng.normal(size=n),
                "when": pd.date_range("2026-01-01", periods=n),
                "inf": np.r_[np.inf, rng.normal(size=n - 1)],
                "null_int": pd.array([None, *range(n - 1)], dtype="Int64"),
                "cat": pd.Categorical(rng.choice(["u", "v"], n)),
            }
        )

    rep = vm.full_suite().run(vm.Dataset(make(30)), vm.Dataset(make(12)))
    assert rep.counts["error"] == 0, [r.detail for r in rep.results if r.status == "error"]
    drifted = [i["name"] for i in rep["FeatureDrift"].blocks[0]["items"] if i["flag"]]
    assert any(name.startswith("note") for name in drifted)
    rep.to_html()


def test_each_suite_has_its_own_family():
    suites = (vm.integrity_suite, vm.split_suite, vm.drift_suite, vm.performance_suite)
    families = [{c.group for c in suite().checks} for suite in suites]
    assert families == [{"Data quality"}, {"Split"}, {"Drift"}, {"Model"}]
    assert sum(len(suite().checks) for suite in suites) == len(vm.full_suite().checks)
    for c in vm.full_suite().checks:
        assert c.compares == (c.group != "Data quality"), c.id


def test_the_same_check_twice():
    cur, ref = pair01(shift=0.8)
    named = [vm.FeatureDrift().only(c).named(f"Drift of {c}") for c in ("a", "b")]
    suite = vm.Suite("Two", [*named, vm.LabelDrift(), vm.LabelDrift("psi")])
    rep = suite.run(cur, ref)
    assert [r.key for r in rep.results] == [
        "Drift of a",
        "Drift of b",
        "LabelDrift",
        "LabelDrift (2)",
    ]
    assert rep["Drift of a"].status == "fail" and rep["Drift of b"].status == "pass"
    assert rep["Drift of a"].accept.startswith('suite["Drift of a"].expect(')
    assert rep["Label drift (2)"] is rep["LabelDrift (2)"] is rep.results[3]
    page = rep._payload()["checks"]
    assert [c["name"] for c in page][2:] == ["Label drift", "Label drift (2)"]
    assert "Feature drift" in page[0]["aka"]  # for a search
    suite["Drift of a"].expect("drifted_share", vm.lte(1)).expect("drifted_features", vm.lte(1))
    assert suite.require("Drift of b").run(cur, ref)["Drift of a"].status == "pass"
    alone = suite.run(cur)
    assert [r.status for r in alone.results][:2] == ["skip", "fail"]  # only the one it named
    left = [len(suite.without(name).checks) for name in ("Drift of a", vm.LabelDrift)]
    assert left == [3, 2]


@pytest.mark.parametrize(
    "another",
    [
        lambda suite: suite.without("LabelDrift"),
        lambda suite: suite + vm.DuplicateRows(),
        lambda suite: vm.integrity_suite() + suite,
        lambda suite: vm.Suite("Own", [suite, vm.DuplicateRows()]),
    ],
    ids=["without", "with a check", "with a suite", "in a new one"],
)
def test_a_copy_of_a_suite_has_its_own_limits(another):
    suite = vm.drift_suite()
    copied = another(suite)
    copied["FeatureDrift"].expect("drifted_share", vm.lt(0.9)).require()
    cur, ref = pair01(shift=0.8)
    share = [s.run(cur, ref)["FeatureDrift"].conditions[-1].high for s in (suite, copied)]
    assert share == [0.3, 0.9] and suite.run(cur)["FeatureDrift"].status == "skip"


def test_what_is_not_a_check_is_named():
    @vm.check("Mine")
    def mine(ctx):
        """Counts something."""

    for wrong, name in ((vm.FeatureDrift, "FeatureDrift"), ("Drift", "'Drift'"), (mine, "mine")):
        for make in (
            lambda c: vm.Suite("Own", [c]),
            lambda c: vm.drift_suite() + c,
            lambda c: vm.GroupBy(c, "g"),
        ):
            with pytest.raises(TypeError, match=f"{name}.* is not a check. Did you forget"):
                make(wrong)
    assert mine.__doc__ == "Counts something."
    alone = vm.Suite("Own", vm.FeatureDrift())  # one check needs no list
    assert [c.id for c in alone.checks] == ["FeatureDrift"]


def test_checks_can_be_named_one_by_one_or_in_a_list():
    names = ["LabelDrift", "Feature drift"]
    for given in (names, [names], [[vm.LabelDrift, vm.FeatureDrift]]):
        left = vm.drift_suite().without(*given)
        assert not {"LabelDrift", "FeatureDrift"} & {c.id for c in left.checks}
        rep = vm.drift_suite().require(*given[:1]).run(frame01(), frame01(seed=1))
        assert rep["LabelDrift"].status == "fail" and "You require" in rep["LabelDrift"].summary


def test_names_that_look_like_numbered_ones():
    checks = [vm.DuplicateRows().named(name) for name in ("A", "A", "A (2)")]
    rep = vm.Suite("Keys", checks).run(frame01())
    assert [r.key for r in rep.results] == [r.name for r in rep.results] == ["A", "A (3)", "A (2)"]
    assert rep["A (2)"] is rep.results[2] and rep["A (3)"] is rep.results[1]
    # A name that you gave comes before the usual one of another check.
    both = vm.Suite("Both", [vm.MissingValues(), vm.LabelDrift().named("Missing values")])
    assert both.run(frame01())["Missing values"].id == "LabelDrift"


def test_a_release_needs_a_verdict_on_the_model(model):
    cur, ref = pair01()
    rep = vm.release_suite().run(cur, ref, model=model, about={"Model version": 3})
    assert rep.passed and rep.about == {"Model version": "3"}
    assert {"Drift", "Model", "Split"} <= {r.group for r in rep.results}
    without = vm.release_suite().run(cur, ref)
    assert not without.passed and without["BaselineComparison"].status == "fail"
    amounts = [ds.df.assign(y=ds.df["a"] * 2, p=ds.df["a"] * 2 + 0.1) for ds in (cur, ref)]
    sides = [vm.Dataset(df, "y", prediction="p") for df in amounts]
    assert vm.release_suite().run(*sides)["BaselineComparison"].status == "pass"

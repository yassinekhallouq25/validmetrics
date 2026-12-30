"""How drift is measured, and how often that is wrong."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from validmetrics.calc.drift import METHODS, measure_drift
from validmetrics.calc.significance import least_p, mmd


def test_auto_drift_needs_size_and_evidence():
    rng = np.random.default_rng(0)

    def draw(n, mean=0.0):
        return pd.Series(rng.normal(mean, 1, n))

    small = measure_drift(draw(60), draw(60), "num")
    assert not small.drifted and small.score > 0.1  # far apart, but only by chance
    tiny = measure_drift(draw(100_000), draw(100_000, 0.03), "num")
    assert not tiny.drifted and tiny.p_value < 0.001  # certain, but too small to matter
    assert measure_drift(draw(300), draw(300, 1), "num").drifted


def test_your_own_measure():
    def mean_gap(a, b):
        return abs(a.mean() - b.mean())

    rng = np.random.default_rng(0)
    a, b = pd.Series(rng.normal(size=500)), pd.Series(rng.normal(1, 1, 500))
    res = measure_drift(a, b, "num", mean_gap, threshold=0.5)
    assert res.drifted and res.method == "mean_gap"
    assert res.score == pytest.approx(mean_gap(a, b))
    assert measure_drift(a, b, "num", mean_gap, threshold=0).drifted


@pytest.mark.parametrize("nothing", [np.nan, None, pd.NA])
def test_no_number_is_no_answer(nothing):
    """Neither "no drift" nor drift. The column counts as not checked."""
    a, b = pd.Series(np.arange(300.0)), pd.Series(np.arange(300.0) + 1000)

    def broken(a, b):
        return nothing

    with pytest.raises(vm.Unavailable, match="broken gave no number"):
        measure_drift(a, b, "num", broken, threshold=0.5)
    with pytest.raises(TypeError, match="returned a str, not a number"):
        measure_drift(a, b, "num", lambda a, b: "far", threshold=0.5)


@pytest.mark.parametrize("method", ["auto", "ks", "wasserstein", lambda a, b: 1.0])
def test_a_threshold_that_can_not_be_one(method):
    """With nan every column was fine, and with -1 every one had drifted."""
    a, wrong = pd.Series(np.arange(300.0)), [np.nan, np.inf, -0.1, "0.1", pd.NA]
    for threshold in [*wrong, 0, 1, 5] if method == "ks" else wrong:  # this one wants a p-value
        with pytest.raises(ValueError, match="threshold .* is none"):
            measure_drift(a, a, "num", method, threshold)
    assert measure_drift(a, a, "num", method, np.float32(0.01))


def test_exactly_at_the_limit():
    """It has drifted, and has the strength 1. The charts say so, and so does every check."""
    rng = np.random.default_rng(0)
    a, b = pd.Series(rng.normal(size=400)), pd.Series(rng.normal(0.2, 1, 400))
    for method in ("wasserstein", "psi", "ks", "mann_whitney"):
        found = measure_drift(a, b, "num", method)
        limit = found.p_value if found.is_test else found.score
        at = measure_drift(a, b, "num", method, limit)
        assert at.drifted and at.strength == 1 and not at.within_chance
        beyond = limit * (0.999 if found.is_test else 1.001)
        assert not measure_drift(a, b, "num", method, beyond).drifted


@pytest.mark.parametrize("method", ["auto", "wasserstein", "psi", "js"])
def test_no_distance_is_allowed_at_all(method):
    """That is what a threshold of 0 says. The same data are still the same."""
    a = pd.Series(np.arange(300.0))
    same, moved = (measure_drift(a, b, "num", method, 0) for b in (a, a + 200))
    assert not same.drifted and same.strength == 0 and not same.within_chance
    assert moved.drifted and moved.strength > 1


@pytest.mark.parametrize("n", [100, 400, 3000])
def test_drift_false_alarms_are_rare(n):
    rng = np.random.default_rng(0)
    alarms = 0
    for _ in range(100):
        a, b = pd.Series(rng.normal(size=n)), pd.Series(rng.normal(size=n))
        c, d = (pd.Series(rng.choice(list("abcdefgh"), n)) for _ in range(2))
        alarms += measure_drift(a, b, "num", comparisons=10).drifted
        alarms += measure_drift(c, d, "cat", comparisons=10).drifted
    assert alarms <= 5


def test_many_categories_and_a_small_batch():
    """Most cities have no row in a small batch. That is no drift."""
    rng = np.random.default_rng(0)
    cities, share = [f"city {i}" for i in range(200)], rng.dirichlet(np.ones(200) * 3)

    def draw(n, share=share):
        return pd.Series(rng.choice(cities, n, p=share))

    before = draw(5000)
    for one, other in ((before, 100), (before, 700), (draw(100), 5000)):
        found = [measure_drift(one, draw(other), "cat").drifted for _ in range(30)]
        assert sum(found) <= 1
    one_city, one_region = share * 0.8, np.where(np.arange(200) < 40, share, 0)
    one_city[7] += 0.2
    for now in (one_city, one_region / one_region.sum()):
        assert all(measure_drift(before, draw(100, now), "cat").drifted for _ in range(10))
    for method in ("chi2", "g_test"):
        found = [measure_drift(before, draw(100), "cat", method).drifted for _ in range(40)]
        assert sum(found) <= 5  # these are at 5%
    names = [pd.Series([f"{side}{i}" for i in range(300)]) for side in "ab"]
    with pytest.raises(vm.Unavailable, match="every value is a different one"):
        measure_drift(*names, "cat")


def test_one_absurd_value_does_not_decide_drift():
    rng = np.random.default_rng(0)
    ref, same, moved = (pd.Series(rng.normal(m, 1, 3000)) for m in (0, 0, 1))
    for method in ("auto", "psi", "wasserstein", "js"):
        for cur, want in ((same, False), (moved, True)):
            cur = cur.copy()
            cur.iloc[0] = 1e6
            assert measure_drift(ref, cur, "num", method).drifted == want, (method, want)


# ---- every method ----


def methods_for(kind):
    return [name for name, method in METHODS.items() if kind in method.kinds]


@pytest.mark.parametrize("method", methods_for("cat"))
def test_every_categorical_method(method):
    rng = np.random.default_rng(0)

    def draw(p):
        return pd.Series(rng.choice(["u", "v"], 3000, p=[p, 1 - p]))

    assert not measure_drift(draw(0.5), draw(0.5), "cat", method).drifted
    assert measure_drift(draw(0.5), draw(0.8), "cat", method).drifted


@pytest.mark.parametrize("method", methods_for("num"))
def test_every_numeric_method(method):
    rng = np.random.default_rng(1)

    def draw(mean):
        return pd.Series(rng.normal(mean, 1, 2000))

    def count(mean):
        return pd.Series(rng.poisson(mean, 2000))

    assert not measure_drift(draw(0), draw(0), "num", method).drifted
    assert measure_drift(draw(0), draw(0.7), "num", method).drifted
    assert not measure_drift(count(1.5), count(1.5), "num", method).drifted
    assert measure_drift(count(1.5), count(2.5), "num", method).drifted


def normal(rng, n):
    return rng.normal(size=n)


def whole(rng, n):
    return rng.poisson(1.5, n)


def mostly_zero(rng, n):
    return np.where(rng.random(n) < 0.8, 0, rng.lognormal(size=n))


def two(rng, n):
    return rng.choice(["yes", "no"], n, p=[0.1, 0.9])


def many(rng, n):
    return np.minimum(rng.zipf(1.6, n), 60).astype(str)


DRAWS = {"num": [normal, whole, mostly_zero], "cat": [two, many]}
NOT_FOR = {("t_test", mostly_zero), ("fisher", many), ("z_test", many)}  # what they can't handle
ALIKE = [
    (method, kind, draw)
    for method, how in METHODS.items()
    for kind in how.kinds
    for draw in DRAWS[kind]
    if how.is_test and method != "mmd" and (method, draw) not in NOT_FOR  # MMD has its own below
]


@pytest.mark.parametrize("method,kind,draw", ALIKE)
def test_every_test_is_as_rarely_wrong_as_it_says(method, kind, draw):
    """A small batch that is like the reference. A limit of 0.05 allows an alarm in 5% of them, and
    in a table with 40 columns, 5% for all columns together."""
    rng = np.random.default_rng(0)
    p = [
        measure_drift(*(pd.Series(draw(rng, n)) for n in (1500, 30)), kind, method).p_value
        for _ in range(300)
    ]
    assert np.mean(np.less(p, 0.05)) < 0.1 and np.mean(np.less(p, 0.05 / 40)) < 0.015


@pytest.mark.parametrize("method", ["wasserstein", "ks", "psi", "js"])
def test_every_numeric_method_agrees_on_clear_cases(method):
    rng = np.random.default_rng(0)
    base = pd.Series(rng.normal(size=4000))
    assert not measure_drift(base, pd.Series(rng.normal(size=4000)), "num", method).drifted
    far = measure_drift(base, pd.Series(rng.normal(1, 1, 4000)), "num", method)
    assert far.drifted and far.strength > 1


@pytest.mark.parametrize(
    "method,name",
    [
        ("ks", "ks_2samp"),
        ("mann_whitney", "mannwhitneyu"),
        ("cramer_von_mises", "cramervonmises_2samp"),
    ],
)
def test_drift_tests_match_scipy(method, name):
    from scipy import stats

    rng = np.random.default_rng(0)
    a, b = pd.Series(rng.normal(size=300)), pd.Series(rng.normal(0.2, 1, 250))
    want = getattr(stats, name)(a, b).pvalue
    assert measure_drift(a, b, "num", method).p_value == pytest.approx(want)


def test_mmd_keeps_its_false_alarm_rate():
    rng = np.random.default_rng(0)
    alarms = 0
    for i in range(200):
        a, b = rng.normal(size=(80, 5)), rng.normal(size=(90, 5))
        alarms += mmd(a, b, seed=i, rounds=99)[1] <= 0.05
    assert 2 <= alarms <= 20
    assert mmd(rng.normal(size=(80, 5)), rng.normal(0.8, 1, size=(90, 5)))[1] < 0.02


@pytest.mark.parametrize("method", ["auto", *methods_for("cat")])
def test_categories_with_nothing_in_common(method):
    """Each of them has few rows, and still the two samples could not differ more."""
    old, new = (pd.Series([f"{side}{i}" for i in range(20)] * 5) for side in "ab")
    if method in ("fisher", "z_test"):  # these take two categories
        old, new = (pd.Series([side] * 40 + ["c"] * 2) for side in "ab")
        old, new = old[old != "c"], pd.Series(["b"] * 40)
    res = measure_drift(old, new, "cat", method)
    assert res.drifted and (res.p_value is None or res.p_value < 1e-9)


@pytest.mark.parametrize("method", [m for m in methods_for("num") if METHODS[m].is_test])
def test_every_test_can_flag_a_wide_table(method):
    """The limit gets smaller with every column, so the p-value has to be able to follow."""
    rng = np.random.default_rng(0)
    old, new, same = (pd.Series(rng.normal(mean, 1, 300)) for mean in (0, 5, 0))
    for columns in (50, 101, 1000):
        res = measure_drift(old, new, "num", method, comparisons=columns)
        assert res.drifted and res.threshold == pytest.approx(0.05 / columns), columns
    assert not measure_drift(old, same, "num", method, comparisons=101).drifted


def test_a_few_rows_can_not_tell():
    few, many = pd.Series([1.0, 2.0, 3.0]), pd.Series(np.arange(3.0) + 100)
    assert least_p(3, 3) == pytest.approx(0.1)  # 2 of the 20 ways to split six rows
    for method in ("ks", "auto", "anderson", "wasserstein", "energy"):
        with pytest.raises(vm.Unavailable, match="too few rows to tell"):
            measure_drift(few, many, "num", method)
    # With a threshold of yours, a distance asks for no proof.
    assert measure_drift(few, many, "num", "wasserstein", 0.1).drifted


@pytest.mark.parametrize("method", ["t_test", "cramer_von_mises", "mmd"])
def test_a_single_row_has_no_spread(method):
    many, one = pd.Series(np.arange(300.0)), pd.Series([1000.0])
    for sides in ((many, one), (one, many)):
        with pytest.raises(vm.Unavailable, match="too few rows to tell"):
            measure_drift(*sides, "num", method)
    assert measure_drift(many, one, "num", "ks").drifted  # its place among the others does tell


@pytest.mark.parametrize("value", [-np.inf, np.inf, -1.0])
def test_custom_distance_must_be_finite_and_nonnegative(value):
    a = pd.Series(np.arange(200))
    with pytest.raises(ValueError, match="finite nonnegative"):
        measure_drift(a, a, "num", lambda x, y: value, threshold=1)
    result = vm.FeatureDrift(method=lambda x, y: value, threshold=1).run(a.to_frame(), a.to_frame())
    assert result.status == "error"


@pytest.mark.parametrize("method", ["psi", "kl", "js", "hellinger", "tvd"])
@pytest.mark.parametrize("sign", [1, -1])
def test_a_common_largest_value_is_not_mixed_with_the_next_one(method, sign):
    """Most rows went from 2 to 1, and no other value changed."""
    ref = pd.Series(sign * np.repeat([0, 1, 2], [900, 660, 440]))
    cur = pd.Series(sign * np.repeat([0, 1, 2], [900, 1080, 20]))
    found = measure_drift(ref, cur, "num", method)
    assert found.drifted and found.score > 0.1
    assert measure_drift(ref, ref, "num", method).score == 0


@pytest.mark.parametrize("method", ["auto", "wasserstein", "energy"])
@pytest.mark.parametrize("changed", [100, 50, 30])
def test_a_small_batch_counts_next_to_a_large_reference(method, changed):
    """A column that is nearly always 0, and in this batch is often 50."""
    ref = pd.Series(np.zeros(300_000))
    ref[:60] = 50.0
    cur = pd.Series(np.where(np.arange(100) < changed, 50.0, 0.0))
    assert measure_drift(ref, cur, "num", method).drifted
    assert measure_drift(cur, ref, "num", method).drifted
    one = pd.Series(np.where(np.arange(100) < 1, 1e9, 0.0))  # one absurd value still says nothing
    assert not measure_drift(ref, one, "num", method).drifted


DISTANCES = [name for name, how in METHODS.items() if not how.is_test]


@pytest.mark.parametrize("method", DISTANCES)
def test_a_distance_leaves_small_batches_alone(method):
    """At its usual threshold, PSI called 59% of such batches drifted. Nothing had changed."""

    names, common = [f"c{k}" for k in range(40)], np.r_[0.5, np.full(39, 0.5 / 39)]
    kind = "num" if METHODS[method].kinds == ("num",) or method in ("js", "hellinger") else "cat"

    def draw(rng, rows, more=0.0):
        if kind == "num":
            return pd.Series(rng.normal(size=rows) + 3 * more)
        return pd.Series(np.where(rng.random(rows) < more, "c1", rng.choice(names, rows, p=common)))

    rngs = [np.random.default_rng(seed) for seed in range(60)]
    found = [measure_drift(draw(g, 5000), draw(g, 150), kind, method, comparisons=8) for g in rngs]
    assert sum(d.drifted for d in found) <= 1
    if method != "cramers_v":  # which chance hardly ever moves that far
        assert sum(d.within_chance for d in found) >= 5
    clear = [measure_drift(draw(g, 5000), draw(g, 150, 0.6), kind, method) for g in rngs[:20]]
    assert all(d.drifted for d in clear)
    # Your own threshold decides alone.
    limit = 0.001
    yours = [measure_drift(draw(g, 5000), draw(g, 150), kind, method, limit) for g in rngs]
    assert all(d.drifted == (d.score >= limit) for d in yours) and yours[0].threshold == limit

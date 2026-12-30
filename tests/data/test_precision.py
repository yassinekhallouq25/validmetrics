"""A probability is compared with a threshold as the decimal number that it was stored for, whatever
the type of its column. What has to hold for any probabilities, with 16, 32 and 64 bits."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import BITS, counted_as_yes
from validmetrics.data.mixups import (
    Given,
    as_decimals,
    as_probabilities,
    corrected,
    left_over,
)

pytest.importorskip("hypothesis")

from hypothesis import example, given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402


@st.composite
def stored(draw, least=1, most=30):
    """Probabilities as a column can hold them: any, short decimals, those right beside one, and
    what that one becomes with fewer bits, although this column has more."""
    bits, near = draw(st.sampled_from(BITS)), draw(st.integers(0, 1000)) / 1000
    kind = np.dtype(bits).type
    short = st.integers(0, 1000).map(lambda k: kind(k / 1000))
    steps = st.integers(-3, 3)
    wide = st.floats(0, 1, width=int(bits[-2:])).map(kind)
    beside = steps.map(lambda k: kind(kind(near) + k * np.spacing(kind(near))))
    coarse = st.sampled_from([kind(np.float16(near)), kind(np.float32(near)), kind(near)])
    some = st.one_of(wide, short, beside, coarse, coarse)
    values = draw(st.lists(some, min_size=least, max_size=most))
    return np.clip(np.array(values, dtype=bits), 0, 1)


def thresholds(p):
    """Those of the column itself, short ones close to them, and any others."""
    own = st.sampled_from([*p.tolist(), *map(float, map(str, p))])
    close = st.sampled_from([round(v, 3) for v in p.tolist()])
    return st.one_of(close, close, own, st.floats(0, 1))


WAYS = {"given": 1, "left over": -1, "model": 1, "model of the other class": -1}


@given(stored())
def test_a_decimal_number_belongs_to_one_stored_number(p):
    v = as_decimals(p.astype(float), p.dtype)
    assert (v.astype(p.dtype) == p).all()
    order = np.argsort(p, kind="stable")
    assert (np.sign(np.diff(v[order])) == np.sign(np.diff(p[order].astype(float)))).all()
    if p.dtype != np.float64:  # it is the one that NumPy prints
        assert v.tolist() == [float(str(k)) for k in p]


# With 16 bits, 0.2 is 0.199951171875. With 64, that is another number, and 0.19999 is above it.
BESIDE = np.array([0.199951171875, 0.19999, 0.2])


@given(
    stored(least=2).flatmap(lambda p: st.tuples(st.just(p), thresholds(p))),
    st.sampled_from([*WAYS]),
)
@example((BESIDE, 0.2), "given")
@example((1 - BESIDE, 0.8), "left over")
@example((np.array([0.699999988, 0.69999999, 0.7]), 0.7), "model")
def test_a_higher_probability_is_never_turned_down(case, way):
    p, threshold = case
    p = np.sort(p)[:: WAYS[way]]
    hit, proba = counted_as_yes(p, threshold, way)
    assert (np.diff(hit.astype(int)) >= 0).all() and (np.diff(proba) >= 0).all()


@given(st.data(), stored(), st.sampled_from([*WAYS]))
def test_a_higher_threshold_never_adds_a_row(data, p, way):
    low, high = sorted([data.draw(thresholds(p)), data.draw(thresholds(p))])
    assert (counted_as_yes(p, high, way)[0] <= counted_as_yes(p, low, way)[0]).all()


@given(st.data(), stored(least=2), st.sampled_from([*WAYS]))
def test_other_rows_change_no_probability(data, p, way):
    threshold, k = data.draw(thresholds(p)), data.draw(st.integers(1, len(p) - 1))
    others = data.draw(st.lists(st.floats(0, 1), min_size=len(p) - k, max_size=len(p) - k))
    changed = np.concatenate([p[:k], np.array(others, dtype=p.dtype)])
    for one, other in zip(
        counted_as_yes(p, threshold, way), counted_as_yes(changed, threshold, way)
    ):
        assert (one[:k] == other[:k]).all()
        assert (
            one[:k] == counted_as_yes(p[:k], threshold, way)[0 if one.dtype == bool else 1]
        ).all()


def can_be_probabilities(p):
    try:
        return bool(as_probabilities(Given.of(p), "p"))
    except ValueError:  # the sum of a row is off by more than rounding explains
        return False


@given(st.integers(0, 10**6), st.integers(2, 12), st.integers(1, 7), st.sampled_from(BITS))
def test_each_row_is_corrected_by_itself(seed, classes, places, bits):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.full(classes, 0.5), 20)
    p = np.where(rng.random((20, 1)) < 0.5, p.round(places), p).astype(bits)
    p[rng.random(p.shape) < 0.05] = np.nan
    p = p[[can_be_probabilities(p[[k]]) for k in range(20)]]
    assert can_be_probabilities(p)
    together, off = corrected(Given.of(p))
    for k in range(len(p)):
        alone, own = corrected(Given.of(p[[k]]))
        assert np.array_equal(alone[0], together[k], equal_nan=True) and own[0] == off[k]


@given(
    st.integers(0, 10**6), st.integers(3, 12), st.integers(1, 3), st.sampled_from([0, 0, 1, 2, 30])
)
def test_rounded_rows_count_alike_with_any_type(seed, classes, places, less):
    """All three types hold three decimals, so they accept the same rows and make the same of them.
    Some rows add up to too little for that."""
    p = np.random.default_rng(seed).dirichlet(np.full(classes, 0.7), 10)
    p[:, 0] = np.maximum(0, p[:, 0] - less / 10**places)
    p = p.round(places)
    for row in p[p.any(axis=1)]:
        found = [Given.of(row[None].astype(bits)) for bits in BITS]
        fine = {can_be_probabilities(np.column_stack(g.columns())) for g in found}
        assert len(fine) == 1
        if fine == {True}:
            made = [corrected(as_probabilities(g, "p"))[0][0] for g in found]
            # A row that adds up stays as it is, with the noise of its type.
            assert np.abs(np.diff(made, axis=0)).max() < 5e-4
            assert np.abs(np.sum(made, axis=1) - 1).max() < 1e-5


@given(st.data(), stored(least=4, most=20), st.booleans())
def test_no_threshold_beats_the_best_one(data, p, rest):
    y = data.draw(st.lists(st.sampled_from(["no", "yes"]), min_size=len(p), max_size=len(p)))
    df = pd.DataFrame({"y": [*y, "no", "yes"], "p": [*p, p[0], p[1]], "gap": np.nan})
    df["p"] = df["p"].astype(p.dtype)
    proba = {"no": "p", "yes": "gap"} if rest else "p"
    data_, threshold = vm.Dataset(df, "y", proba=proba, features=[]), data.draw(thresholds(p))
    found = vm.ThresholdExplorer().run(data_, threshold=threshold, positive="yes")
    curve = np.array(found.blocks[0]["curve"], dtype=float)
    f1 = 2 * curve[:, 1] / np.maximum(1, 2 * curve[:, 1] + curve[:, 2] + curve[:, 3])
    assert found.metrics["best_f1"] == f1.max()
    assert f1[curve[:, 0] == found.metrics["best_f1_threshold"]] == f1.max()
    assert (np.diff(curve[:, 1] + curve[:, 2]) <= 0).all()  # fewer rows with each step up
    quality = vm.ClassificationQuality().run(data_, threshold=threshold, positive="yes")
    (here,) = f1[curve[:, 0] == threshold]
    assert quality.metrics["f1.yes"] == pytest.approx(here)


@given(st.integers(0, 10**6), st.sampled_from([("float16", 3), ("float32", 6), ("float64", 15)]))
@example(2, ("float64", 1))
def test_what_is_left_over_of_a_decimal_number_is_exact(k, how):
    bits, places = how
    k = min(k, 10**places)
    p = np.array([(10**places - k) / 10**places], dtype=bits)
    assert left_over(as_decimals(p.astype(float), p.dtype))[0] == k / 10**places


@given(
    st.lists(
        st.one_of(
            st.floats(0, 1),
            st.integers(0, 9000).map(lambda k: 1 - k * 2.0**-53),
            st.integers(0, 10**15).map(lambda k: k / 10**15),
        )
    )
)
def test_different_numbers_leave_different_rests(values):
    p = np.unique(np.array([*values, 0.5, 1.0]))
    p = np.unique(np.concatenate([p, np.nextafter(p, 0)]))
    rest = left_over(p)
    assert (np.diff(rest) <= 0).all() and (np.diff(rest[p >= 0.5]) < 0).all()
    assert rest[-1] == 0 and (rest[:-1] > 0).all()
    assert np.abs(rest - (1 - p)).max() <= 2.0**-53

"""Categories that the reference never had."""

import numpy as np
import pandas as pd

import validmetrics as vm
from samples import block, ds, frame


def test_new_categories_allow_for_rare_values():
    def cities(seed, n=400):
        rng = np.random.default_rng(seed)
        city = [f"c{i}" for i in rng.zipf(1.6, n) % 5000]
        return pd.DataFrame({"city": city, "plan": rng.choice(["s", "m"], n)})

    cur, ref = cities(1), cities(2)
    quiet = vm.NewCategories().run(vm.Dataset(cur), vm.Dataset(ref))
    assert quiet.metrics["new_category_share"] > 0 and quiet.status == "pass"
    cur.loc[:9, "plan"] = "xl"
    assert vm.NewCategories().run(vm.Dataset(cur), vm.Dataset(ref)).status == "warn"


def test_new_spellings_of_known_categories():
    cur, ref = frame(seed=1), frame(seed=2)
    for d in (cur, ref):
        d["g"] = d["g"].map({"x": "New York", "y": "Oslo", "z": "Rome"})
    cur["g"] = cur["g"].replace({"New York": "new-york", "Oslo": "OSLO "})
    sizes = [ds(d.assign(size=size)) for d, size in ((cur, "1.5"), (ref, "15"))]
    assert vm.NewCategories().run(*sizes).fix == ""  # 1.5 is no spelling of 15, so it stays new
    res = vm.NewCategories().run(ds(cur), ds(ref))
    assert "looks like 'New York'" in res.summary or "looks like 'Oslo'" in res.summary
    assert set(res.blocks[0]["rows"][0][-1].split(", ")) == {"New York", "Oslo"}
    scope = dict(df=cur.copy())
    exec(res.fix, scope)
    assert vm.NewCategories().run(ds(scope["df"]), ds(ref)).status == "pass"


def test_one_new_spelling_among_many_rare_values():
    rng = np.random.default_rng(0)
    ref, cur = (pd.DataFrame({"shop": [f"Shop {i}" for i in rng.zipf(1.6, 1000)]}) for _ in "ab")
    assert vm.NewCategories().run(cur, ref).status == "pass"  # chance explains the rare ones
    place = cur.index[cur["shop"] == "Shop 1"][0]
    cur.loc[place, "shop"] = "SHOP  1"
    res = vm.NewCategories().run(cur, ref)
    assert res.status == "warn" and list(res.rows[res.rows].index) == [place]
    assert res.metrics["unexpected_share"] == 0.001 < res.metrics["new_category_share"]
    assert res.fix == 'df["shop"] = df["shop"].replace({"SHOP  1": "Shop 1"})'


def test_a_spelling_of_two_known_categories_is_not_replaced():
    old = pd.DataFrame({"area": ["West Side", "Westside", "East Side"] * 50})
    new = old.replace({"West Side": "WEST SIDE", "East Side": "EAST SIDE"})
    res = vm.NewCategories().run(new, old)
    assert res.fix == 'df["area"] = df["area"].replace({"EAST SIDE": "East Side"})'


def test_what_can_mean_something_else_is_not_replaced():
    for known, new, alike in (("A-15", "A15", True), ("Aa", "AA", True), ("A1.5", "A15", False)):
        sides = (pd.DataFrame({"code": [one, "B2"] * 50}) for one in (new, known))
        res = vm.NewCategories().run(*sides)
        assert res.status == "fail" and res.metrics["affected_columns"] == 1 and not res.fix
        assert (f"'{new}', which looks like '{known}'" in res.summary) == alike
        assert ("no code" in res.blocks[0]["note"]) == alike


def test_a_new_category_that_is_a_typo():
    rng = np.random.default_rng(0)
    old = pd.DataFrame({"city": rng.choice(["Lisbon", "Madrid"], 4000), "g": ["u", "v"] * 2000})
    now = old.copy()
    now.loc[:9, "city"], now.loc[:399, "g"] = "Lisobn", "w"
    res = vm.NewCategories().run(now, old)
    assert res.status in ("warn", "fail")
    table = block(res, "Unseen categories")
    assert "Lisbon" in str(next(r for r in table["rows"] if r[0] == "city"))
    bars = block(res, "Share of rows with a new category")["items"]
    assert [i["label"] for i in bars] == ["g", "city"]


def test_the_sentence_names_what_is_new():
    """It is all that an alert in a chat says."""
    old = pd.DataFrame({"shop": ["web", "app"] * 100, "city": ["Oslo", "Rome"] * 100})
    old["y"] = ["a", "b"] * 100
    new = old.copy()
    new.loc[:9, "shop"] = "phone"
    said = vm.NewCategories().run(ds(new), ds(old)).summary
    assert said == "5% of rows have a new category in shop, such as 'phone'."
    new.loc[:19, "city"] = "Oslo "
    said = vm.NewCategories().run(ds(new), ds(old)).summary
    assert said.startswith("2 columns") and "'Oslo ', which looks like 'Oslo'" in said
    new.loc[:9, "y"] = "c"
    assert vm.NewLabels().run(ds(new), ds(old)).summary == "1 new class appears: c."
    said = vm.SchemaMatch().run(ds(old.assign(extra="x", city=1.5)), ds(old)).summary
    assert "Unexpected: extra. city went from category to number." in said

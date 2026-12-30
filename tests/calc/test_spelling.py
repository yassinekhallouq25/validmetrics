"""What counts as another spelling of a category."""

import pandas as pd
import pytest

from validmetrics.calc.spelling import likely_typos, spelling, surely_the_same


@pytest.mark.parametrize(
    "names",
    [
        ("New York", "new-york", "NEW YORK ", "New_York", "NewYork"),
        ("São Paulo", "sao paulo", "SÃO PAULO"),
        ("COVID-19", "Covid 19", "covid19"),
        ("Shop 1", "SHOP-1", "Shop (1)"),
        ("St. John's", "st johns"),
        ("U.S.", "us"),
        ("A1.5", "a1.5", "A-1.5"),
        ("10 000", " 10  000 "),
    ],
)
def test_several_spellings_of_one_category(names):
    assert len({*map(spelling, names)}) == 1


@pytest.mark.parametrize(
    "names",
    [
        ("1.5", "15", "-15", "1,5", "1-5", "1/5", "5%"),
        ("version 1.10", "version 11.0", "version 110"),
        ("under 5", "under -5"),
        ("0-10", "010", "0-1"),
        ("A", "A-", "A+"),
        ("BBB", "BBB-"),
        ("C", "C++", "C#"),
        ("<5", ">5", "5"),
        ("+", "-", "?"),
        ("test", "tests"),
        ("バス", "パス", "ハス"),  # bus, pass, lotus
        ("ขาว", "ข่าว", "ข้าว"),  # white, news, rice
    ],
)
def test_categories_that_only_look_alike(names):
    """To take two of these for one, and to offer to merge them, would destroy information."""
    assert len({*map(spelling, names)}) == len(names)


@pytest.mark.parametrize(
    "names",
    [
        ("New York", "new-york", "NEW YORK ", "New_York"),
        ("Oxford Univ. Press", "Oxford Univ Press", "oxford univ press."),
        ("Shop 1", "shop  1 ", "SHOP 1"),
        ("COVID-19", "Covid-19", "covid - 19"),
        ("A ", "A"),
        ("caf\u00e9", "Cafe\u0301"),  # the same letter, stored in two ways
    ],
)
def test_spellings_that_can_only_mean_the_same(names):
    assert surely_the_same(names)


@pytest.mark.parametrize(
    "names",
    [
        ("A-15", "A15"),
        ("A 15", "A15"),
        ("COVID-19", "Covid 19"),
        ("Shop 1", "Shop (1)"),
        ("abc-.5", "abc.5"),
        ("AA", "Aa"),  # genes
        ("c", "C"),  # blood groups
        ("mW", "MW"),
        ("m/s", "ms"),
        ("valide", "validé"),
        ("West Side", "Westside"),
        ("re-sign", "resign"),
        ("NA", "N.A."),
        ("1 5", "15"),
    ],
)
def test_spellings_that_can_mean_two_things(names):
    assert not surely_the_same(names)


def counts(**rows):
    return pd.Series(rows)


@pytest.mark.parametrize("wrong", ["Marride", "Marrid", "Marrieed", "Marreid", "Narried"])
def test_one_slip_of_the_hand(wrong):
    assert likely_typos(counts(Married=5000, Single=4000, **{wrong: 3})) == {wrong: "Married"}


@pytest.mark.parametrize(
    "rows",
    [
        {"Married": 5000, "Unmarried": 3},  # two letters more
        {"slow": 5000, "low": 3},  # short words are often close
        {"Plan alpha": 5000, "Plan beta": 3},
        {"Level 1": 5000, "Level 2": 3},  # another number is another thing
        {"Austria": 5000, "Austria ": 300, "Australia": 3},
        {"Female": 5000, "Male": 4},
        {"Berlin": 100, "Merlin": 40},  # not rare
        {"Married": 60, "Marrid": 3},  # not rare next to the other one
    ],
)
def test_words_that_are_close_and_no_typos(rows):
    assert likely_typos(counts(**rows)) == {}


def test_names_of_many_people_are_no_typos():
    rows = {f"Person{chr(65 + i)}{chr(65 + j)}": 1 for i in range(26) for j in range(26)}
    assert likely_typos(counts(Personal=200, **rows)) == {}

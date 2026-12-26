"""What counts as another spelling of a category."""

import pytest

from validmetrics.calc.spelling import spelling, surely_the_same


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

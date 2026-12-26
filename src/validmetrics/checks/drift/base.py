"""What every check on drift builds on."""

from __future__ import annotations

from ...core import Check

# The two datasets, and what a sentence calls them. A report puts their names there.
SIDES = {"reference": "the reference", "current": "the current data"}


class DriftCheck(Check):
    """Compares the current data with a reference."""

    group = "Drift"
    requires = ("reference",)

"""How the package is put together, and whether its documentation is true."""

import ast
import importlib
import inspect
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import validmetrics as vm
from samples import REPO
from validmetrics import checks as C
from validmetrics import rules as r


def read(path):
    return (REPO / path).read_text(encoding="utf-8")


def test_every_check_is_reachable_and_described():
    grouped = C.INTEGRITY + C.SPLIT + C.DRIFT + C.PERFORMANCE
    every = [*grouped, *C.BATCH, *C.CONFIGURED]
    assert len(every) == len(set(every)) == len(C.__all__)
    in_full = {c.id for c in vm.full_suite().checks}
    assert in_full == {c.__name__ for c in grouped}
    for c in [*grouped, *C.BATCH]:
        assert c.name and c.group and c.question.endswith("?"), c


def test_documentation_lists_every_check_and_example_works():
    listed = read("docs/CHECKS.md")
    with_rows = listed.split("\n## Checks that know the rows")[1].split("\n## ")[0]
    for c in C.__all__:
        check = getattr(C, c)
        if isinstance(check, type):
            assert f"`{c}" in listed, c
            assert (f"`{c}`" in with_rows) == (check.finds_rows or check is C.GroupBy), c
    guide = read("docs/GUIDE.md") + read("docs/PRODUCTION.md")
    used = set(re.findall(r"\bvm\.([A-Za-z_]+)", guide + read("README.md") + listed))
    assert len(used) > 30 and all(hasattr(vm, name) for name in used), used
    for name in set(re.findall(r"\br\.([a-z_]+)\(", guide)):
        assert hasattr(r, name), name


def test_documentation_tells_what_a_check_can_leave_out():
    listed = read("docs/CHECKS.md")
    table = listed.split("\n## What a pass covers")[1].split("\n## ")[0]
    named = set(re.findall(r"^\| `(\w+)`", table, flags=re.M))
    checks = [*(check for _, check in every_check()), C.GroupBy]
    assert named == {c.__name__ for c in checks if "Coverage(" in inspect.getsource(c)}


def test_the_changes_of_this_version_are_listed():
    listed = read("CHANGELOG.md")
    assert re.findall(r"^## (.+)$", listed, flags=re.M)[0] == vm.__version__


def test_documentation_names_every_file():
    listed = set(re.findall(r"`(\w+\.py)`", read("CONTRIBUTING.md")))
    of_the_tests = {path.name for path in (REPO / "tests").glob("*.py")}
    assert listed - of_the_tests == {path.name for path in ROOT.rglob("*.py")}


def python_in(path):
    return [textwrap.dedent(b) for b in re.findall(r"```python\n(.*?)```", read(path), re.DOTALL)]


def test_links_between_the_documents_lead_somewhere():
    pages = ("README.md", "CONTRIBUTING.md", "CHANGELOG.md", "docs/GUIDE.md", "docs/CHECKS.md")
    pages += ("docs/PRODUCTION.md",)
    for page in pages:
        found = re.findall(r"\]\((?!http)([^)\s]+)\)", read(page))
        for link in found + re.findall(r'(?:src|href)="(?!http)([^"]+)"', read(page)):
            file, _, title = link.partition("#")
            target = (REPO / page).parent / file if file else REPO / page
            assert target.exists(), f"{page}: {link}"
            if title:
                titles = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), flags=re.M)
                slugs = {re.sub(r"[^\w\- ]", "", t.lower()).replace(" ", "-") for t in titles}
                assert title in slugs, f"{page}: {link}"


def test_the_examples_in_the_documents_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first, *others = python_in("docs/GUIDE.md")
    names = {}
    exec(first, names)
    assert (tmp_path / "report.html").exists()
    # The later ones need more columns, a second model and stored predictions.
    model = make_pipeline(
        make_column_transformer(("passthrough", ["months", "bill"])), LogisticRegression()
    )
    rng, tables = np.random.default_rng(1), {}
    for name in ("df", "train_df", "test_df"):
        table = names[name].assign(email="a@b.com", comment="it works very well for all of us")
        for column, values in {"plan": ["Basic", "Pro"], "region": list("NS")}.items():
            table[column] = rng.choice(values, len(table))
        table["postcode"], table["refunded"] = rng.integers(10, 15, len(table)), False
        tables[name] = table
    x = ["months", "bill"]
    model.fit(tables["train_df"][x], tables["train_df"]["churned"])
    for name in ("train", "test"):
        table = tables[f"{name}_df"]
        names[name] = vm.Dataset(table, label="churned", index="customer_id", name=name.title())
        stored = table.assign(
            pred=model.predict(table[x]), p_yes=model.predict_proba(table[x])[:, 1]
        )
        tables["old_df" if name == "train" else "batch_df"] = stored
    names.update(tables, model=model, new_model=model)
    production = python_in("docs/PRODUCTION.md")
    offline = [b for b in production if "to_slack" not in b and "mlflow" not in b]
    offline = [b for b in offline if "serve()" not in b]  # which goes on until you stop it
    assert len(offline) == 4
    for block in others + python_in("README.md") + offline:
        try:
            exec(block, names)
        except AssertionError as stop:  # what the example is about
            assert "raise_if_" in block and type(stop).__name__ in (
                "ValidationFailed",
                "AlertRaised",
            )


def test_the_checks_in_the_guide_work():
    names = {"vm": vm}
    exec("\n".join(b for b in python_in("docs/GUIDE.md") if "Refund rate" in b), names)
    df = pd.DataFrame({"plan": ["Basic", "Pro"] * 50, "refunded": [True] * 10 + [False] * 90})
    for check in (names["RefundRate"](), names["refund_rate"]().expect("rate", vm.lt(0.05))):
        res = check.run(df)
        assert res.status == "fail" and res.metrics["rate"] == pytest.approx(0.1)
        assert res.group == "Business" and len(res.blocks[0]["items"]) == 2
    assert names["RefundRate"]().run(df).data["by_plan"]["Pro"] == pytest.approx(0.1)


# ---- how the code is organised ----

ROOT = Path(vm.__file__).parent
ENV = {**os.environ, "PYTHONPATH": str(ROOT.parent)}
# A part may only use itself and those before it.
PARTS = ("errors", "wording", "snippets", "version", "calc", "data", "display", "core", "rules")
PARTS += ("checks", "report", "suites", "monitoring", "cli", "__main__", "integrations")
LATE = {("core/results.py", "report")}  # to show a single result as a page, inside a function
# A folder or file of ``checks``: the group of its checks in a report.
FAMILIES = {
    "quality": "Data quality",
    "split": "Split",
    "drift": "Drift",
    "model": "Model",
    "batch": "Batch",
    "rules": "Rules",
}


def imports():
    """(file, what it imports from this package) such as ("checks/split.py", "calc.dates")."""
    for path in ROOT.rglob("*.py"):
        place = path.relative_to(ROOT)
        for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(n, ast.ImportFrom) or not n.level:
                continue
            above = place.parts[: len(place.parts) - n.level]
            for name in [n.module] if n.module else [a.name for a in n.names]:
                yield place.as_posix(), ".".join([*above, name])


def every_check():
    """(its family, the class) for each check that a user can reach or that should be."""
    for family in FAMILIES:
        files = [ROOT / "checks" / f"{family}.py", *(ROOT / "checks" / family).glob("*.py")]
        for path in files:
            if not path.exists() or path.stem == "__init__":
                continue
            name = ".".join(path.relative_to(ROOT.parent).with_suffix("").parts)
            for check in vars(importlib.import_module(name)).values():
                own = isinstance(check, type) and check.__module__ == name
                if own and issubclass(check, vm.Check) and check.name:
                    yield family, check


def test_each_part_only_uses_those_before_it():
    found = list(imports())
    assert {file.split("/")[0].replace(".py", "") for file, _ in found} >= set(PARTS[4:])
    for file, used in found:
        part, other = file.split("/")[0].replace(".py", ""), used.split(".")[0]
        if part != "__init__" and (file, other) not in LATE:
            assert PARTS.index(other) <= PARTS.index(part), f"{file} uses {used}"


def test_the_package_works_without_other_tools():
    """Nothing outside ``integrations`` loads them, or what they need."""
    code = "import sys, validmetrics, validmetrics.cli; print(*sys.modules)"
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=ENV)
    names = loaded.stdout.split()
    assert "validmetrics.monitoring" in names, loaded.stderr
    assert not {"mlflow", "smtplib", "validmetrics.integrations"} & set(names)


def test_families_of_checks_do_not_use_each_other():
    for file, used in imports():
        _, *family = Path(file).with_suffix("").parts[:2]
        if file.startswith("checks/") and family[0] in FAMILIES and used.startswith("checks."):
            assert used.split(".")[1] in ("shared", family[0]), f"{file} uses {used}"


def test_every_check_is_listed_and_in_the_folder_of_its_group():
    found = list(every_check())
    assert len(found) == len(C.__all__) - 1  # all but GroupBy, which repeats another check
    for family, check in found:
        assert check.__name__ in C.__all__, f"{check.__name__} is in no list"
        assert check.group == FAMILIES[family], check.__name__


def test_only_the_first_step_of_a_check_sees_the_data():
    for _, check in every_check():
        todo, seen = ["default_conditions", "show"], set()
        while todo:  # these two, and all that they call
            name = todo.pop()
            step = getattr(check, name, None)
            if name in seen or not callable(step) or isinstance(step, type):
                continue
            seen.add(name)
            tree = ast.parse(textwrap.dedent(inspect.getsource(step)))
            used = {getattr(n, "arg", None) or getattr(n, "id", None) for n in ast.walk(tree)}
            assert "ctx" not in used, f"{check.__name__}.{name}"
            todo += [
                n.attr
                for n in ast.walk(tree)
                if isinstance(n, ast.Attribute) and getattr(n.value, "id", "") == "self"
            ]

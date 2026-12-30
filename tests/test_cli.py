"""The command line."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import frame01, weekly
from validmetrics.cli import _File, main


def test_cli(tmp_path, capsys):
    names = ("cur.csv", "ref.csv", "report.html", "trends.html", "runs")
    cur, ref, report, trends, runs = (str(tmp_path / name) for name in names)
    frame01(seed=1, shift=1).to_csv(cur, index=False)
    frame01(seed=2).to_csv(ref, index=False)
    args = ["run", "--current", cur, "--reference", ref, "--label", "y", "--suite", "drift"]
    args += ["--html", report, "--history", runs]
    assert main(args) == 1
    assert main([*args, "--fail-on", "never"]) == 0
    assert main(["history", runs, "--html", trends]) == 0
    assert Path(report).exists() and Path(trends).exists()
    assert '"names":["cur.csv","ref.csv"]' in Path(report).read_text(encoding="utf-8")
    assert '"type":"rows"' in Path(report).read_text(encoding="utf-8")
    main([*args, "--no-examples"])
    assert '"type":"rows"' not in Path(report).read_text(encoding="utf-8")
    assert main(["run", "--current", cur, "--label", "nope"]) == 2


def test_cli_threshold(tmp_path, capsys):
    path, out = str(tmp_path / "scores.csv"), tmp_path / "out.json"
    frame01(seed=1).assign(p=np.linspace(0, 1, 1500)).to_csv(path, index=False)
    args = ["run", "--current", path, "--label", "y", "--proba", "p", "--suite", "performance"]
    args += ["--fail-on", "never", "--json", str(out)]
    assert main([*args, "--threshold", "0.9"]) == 0
    checks = {c["id"]: c for c in json.loads(out.read_text(encoding="utf-8"))["checks"]}
    share_called_1 = checks["ClassificationQuality"]["metrics"]
    assert share_called_1["tpr"] < 0.2
    assert main([*args, "--threshold", "9"]) == 2
    assert "from 0 to 1" in capsys.readouterr().err


def test_cli_tells_a_failed_check_from_no_verdict(tmp_path, capsys):
    path, empty = str(tmp_path / "new.csv"), str(tmp_path / "empty.csv")
    df = frame01(seed=1).assign(p=lambda d: d["y"], stars=np.arange(1500) % 5)
    df.to_csv(path, index=False)
    Path(empty).write_text("", encoding="utf-8")

    def ends(*args, current=path):
        code = main(["run", "--current", current, "--label", "y", "--prediction", "p", *args])
        return code, capsys.readouterr().err

    assert ends("--suite", "performance") == (0, "")
    main(["run", "--current", path, "--label", "y", "--prediction", "p", "--positive", "0"])
    assert "Predicts y (2 classes). The positive class is 0" in capsys.readouterr().out
    required = ends("--suite", "performance", "--require", "BaselineComparison")
    assert required[0] == 1  # skipped, although you count on it
    for code, said in (
        ends("--suite", "drift"),  # everything skipped
        ends("--require", "Typo"),
        ends(current=empty),
        ends(current=str(tmp_path / "new.xlsx")),
        ends("--html", str(Path(empty) / "r.html")),  # not a folder
    ):
        assert code == 2 and said.startswith("validmetrics: ") and "Traceback" not in said, said
    assert ends("--suite", "drift", "--fail-on", "never")[0] == 0
    assert main(["history", str(tmp_path / "none"), "--html", "x.html"]) == 2
    main(["run", "--current", path, "--label", "stars", "--suite", "integrity"])
    assert "validmetrics: stars holds 5 different whole numbers" in capsys.readouterr().err


def test_cli_can_stop_at_warnings(tmp_path):
    path = str(tmp_path / "new.csv")
    frame01().assign(stars=np.arange(1500) % 5).to_csv(path, index=False)
    args = ["run", "--current", path, "--label", "stars", "--suite", "integrity"]
    assert main(args) == 0  # it only says that stars could be amounts
    assert main([*args, "--fail-on", "warn"]) == 1
    assert main([*args, "--fail-on", "warn", "--task", "classification"]) == 0


def test_cli_monitors_batches(tmp_path, capsys):
    ref, runs, page = (str(tmp_path / name) for name in ("ref.json.gz", "runs", "r.html"))

    def week(w, **settings):
        path = str(tmp_path / f"{w}.csv")
        weekly(w, **settings).to_csv(path, index=False)
        return path

    made = ["reference", "--data", week(0, n=2000), "--label", "y", "--datetime", "when"]
    assert main([*made, "--out", ref]) == 0
    watch = ["monitor", "--reference", ref, "--history", runs, "--every", "7D"]
    for w in (1, 2, 3):
        assert main([*watch, "--current", week(w), "--about", "Model version=churn 3"]) == 0
    assert "no alerts\nModel version: churn 3" in capsys.readouterr().out
    assert main([*watch, "--current", week(4, n=20), "--html", page, "--trends", page]) == 1
    assert "1 alert\n- Batch size: 20 rows" in capsys.readouterr().out and Path(page).exists()
    assert main(["overdue", "--history", runs, "--every", "7D"]) == 1
    assert "The next one was due" in capsys.readouterr().out
    assert main(["overdue", "--history", runs, "--every", "20000D"]) == 0
    assert main([*watch, "--current", week(5), "--about", "churn"]) == 2
    assert main(["monitor", "--reference", week(6), "--history", runs, "--current", week(6)]) == 2
    assert "is no saved reference" in capsys.readouterr().err


def test_cli_makes_the_folders_it_writes_to(tmp_path, capsys):
    data, new = tmp_path / "data.csv", tmp_path / "new"
    frame01().to_csv(data, index=False)
    files = {"--html": new / "a" / "r.html", "--json": new / "b" / "r.json"}
    args = ["run", "--current", str(data), "--label", "y", "--suite", "integrity"]
    assert main(args + [str(part) for pair in files.items() for part in pair]) == 0
    out = new / "c" / "reference.json.gz"
    assert main(["reference", "--data", str(data), "--label", "y", "--out", str(out)]) == 0
    assert all(path.exists() for path in (*files.values(), out))


@pytest.mark.parametrize(
    "name,how",
    [
        ("data.csv", {"sep": ";", "decimal": ","}),  # from Excel in most of Europe
        ("data.csv", {"sep": ";", "decimal": ",", "encoding": "cp1252"}),
        ("data.csv", {"sep": ";"}),
        ("data.csv", {"sep": "\t"}),
        ("data.tsv", {"sep": ","}),
        ("data.csv.gz", {}),
        ("data.tsv.zip", {"sep": "\t"}),
        ("data.txt", {"sep": "\t", "encoding": "utf-16"}),  # "Unicode text" from Excel
        ("data.csv", {"index": True}),  # with the index of pandas, which only counts the rows
    ],
)
def test_cli_reads_a_file_however_it_was_saved(name, how, tmp_path, capsys):
    def found(path):
        assert main(["run", "--current", str(path), "--label", "y", "--json", out]) == 0
        said = json.loads(Path(out).read_text(encoding="utf-8"))["checks"]
        return [(c["id"], c["status"], c["summary"]) for c in said if c["id"] != "PredictionSpeed"]

    out, plain, other = str(tmp_path / "out.json"), tmp_path / "plain.csv", tmp_path / name
    table = frame01(1200).rename(columns={"c": "café"})
    table.to_csv(plain, index=False)
    table.to_csv(other, **{"index": False, **how})
    assert found(other) == found(plain)
    assert ("read as Windows-1252" in capsys.readouterr().err) == (how.get("encoding") == "cp1252")
    frame01()[["a"]].to_csv(plain, index=False)  # one column alone is fine
    assert main(["run", "--current", str(plain), "--suite", "integrity"]) == 0


@pytest.mark.parametrize("ending", ["csv", "tsv"])
def test_cli_says_when_two_columns_have_one_name(ending, tmp_path, capsys):
    """pandas calls the second one "label.1". Then the first one decided, whichever was right."""
    path, sep = tmp_path / f"twice.{ending}", {"csv": ",", "tsv": "\t"}[ending]

    def run(*names):
        rows = [names, *([f"{i * i}", *(f"{k % 2}" for k in (i, i + 1, i))] for i in range(200))]
        path.write_text("\n".join(map(sep.join, rows)), encoding="utf-8-sig")
        args = ["run", "--current", str(path), "--label", "label", "--prediction", "p"]
        return main([*args, "--suite", "performance"]), capsys.readouterr().err

    for names in (("x", "label", "label", "p"), ("x", '"label"', "label", "p")):
        code, said = run(*names)
        assert code == 2 and "more than one column called 'label'" in said
    assert run("x", "label", "Label", "p") == run("", "label", "", "p") == (0, "")


@pytest.mark.parametrize(
    "ending, text", [("csv", ""), ("csv", "a,y\n"), ("csv", "a,y\n1,2\n1,2,3\n"), ("json", "{")]
)
def test_cli_says_which_file_it_cannot_read(ending, text, tmp_path, capsys):
    fine, other = tmp_path / "fine.csv", tmp_path / f"other.{ending}"
    frame01().to_csv(fine, index=False)
    other.write_text(text)
    assert main(["run", "--current", str(fine), "--reference", str(other)]) == 2
    assert str(other) in capsys.readouterr().err


def test_cli_keeps_all_digits_of_long_ids(tmp_path, capsys):
    """With one gap, pandas reads whole numbers as floats, and 2**53 + 1 became 2**53."""
    paths = [tmp_path / name for name in ("cur.csv", "ref.csv")]
    for path, odd in zip(paths, (1, 0)):
        ids = ["", *(str(2**53 + 2 * i + odd) for i in range(200))]
        rows = [f"{k},{odd * 300 + i},{i % 2 or 1e300}" for i, k in enumerate(ids)]
        path.write_text("\n".join(["id,x,z", *rows]), encoding="utf-8")
    args = ["run", "--current", str(paths[0]), "--reference", str(paths[1]), "--index", "id"]
    main([*args, "--suite", "split", "--json", str(tmp_path / "out.json")])
    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    ids = next(c for c in out["checks"] if c["id"] == "IndexOverlap")
    assert ids["status"] == "pass" and ids["metrics"]["shared_ids"] == 0
    assert "1 row has no ID" in ids["summary"]


def test_cli_knows_its_version(capsys):
    with pytest.raises(SystemExit) as end:
        main(["--version"])
    assert end.value.code == 0 and capsys.readouterr().out == f"validmetrics {vm.__version__}\n"


def written(path, countries, codes, n=300):
    """A file with a country and a code in each row."""
    rows = [f"{countries[i % len(countries)]},{codes[i % len(codes)]},{i % 7}" for i in range(n)]
    path.write_text("\n".join(["country,zip,x", *rows]), encoding="utf-8")
    return str(path)


def results(tmp_path, *args):
    main([*args, "--json", str(tmp_path / "out.json")])
    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    return {c["id"]: c for c in out["checks"]}


def test_cli_reads_codes_as_they_are_written(tmp_path):
    ref = written(tmp_path / "ref.csv", ["NA", "DE", "US"], ["01234", "1234", "75001"])
    cur = written(tmp_path / "cur.csv", ["DE", "US"], ["75001", "99999"])  # no code tells here
    found = results(tmp_path, "run", "--current", cur, "--reference", ref)
    assert found["SchemaMatch"]["status"] == "pass"
    assert "in zip, such as '99999'." in found["NewCategories"]["summary"]
    found = results(tmp_path, "run", "--current", ref)
    assert found["MissingValues"]["status"] == "pass"


@pytest.mark.parametrize(
    "column, gap",
    [
        (["NA", "DE", "US"], False),
        (["NA", "EMEA", "APAC", ""], False),
        (["NA", "Paris", "Rome"], True),
        (["NA", "1", "2.5"], True),
        (["NA", "YES", "NO"], True),
        (["NA", "TRUE", "FALSE"], True),
        (["NA", "None"], True),
    ],
)
def test_na_is_a_gap_unless_it_is_a_code(column, gap, tmp_path):
    path = written(tmp_path / "a.csv", column, ["0", "10"])
    df = _File(path).table([])
    assert df["country"].isna().iloc[0] == gap and df["zip"].dtype == "int64"
    assert _File(path).table(["country"])["country"].isna().iloc[0]  # such as a label


def test_a_batch_is_read_like_its_reference(tmp_path):
    path = written(tmp_path / "a.csv", ["NA", "DE", "US"], ["01234", "75001"])
    new = _File(path).table([])
    assert new["zip"].iloc[0] == "01234" and new["country"].iloc[0] == "NA"
    batch = _File(written(tmp_path / "b.csv", ["NA", "DE"], ["75001"]))
    assert batch.table([], new)["zip"].iloc[0] == "75001"
    # One that an older version made has the number and the gap.
    old = pd.DataFrame({"country": [None, "DE"], "zip": [1234, 75001]})
    same = _File(path).table([], old)
    assert same["zip"].iloc[0] == 1234 and pd.isna(same["country"].iloc[0])


def test_cli_monitors_codes(tmp_path):
    train = written(tmp_path / "a.csv", ["NA", "DE", "US"], ["01234", "75001", "20095"])
    batch = written(tmp_path / "b.csv", ["DE", "US", "NA"], ["75001", "20095"])
    saved = str(tmp_path / "ref.json.gz")
    assert main(["reference", "--data", train, "--out", saved]) == 0
    args = ["monitor", "--reference", saved, "--history", str(tmp_path / "runs")]
    main([*args, "--current", batch, "--at", "2026-01-01"])
    run = vm.History(tmp_path / "runs").runs()[-1]
    status = {c["id"]: c["status"] for c in run["checks"]}
    assert status["SchemaMatch"] == status["NewCategories"] == status["NewMissingValues"] == "pass"


def test_the_command_line_can_say_what_the_model_learned_from(tmp_path, capsys):
    """The model is right about all rows of the reference, and about 84% later."""
    rng, sides = np.random.default_rng(0), []
    for k, right in enumerate((1, 0.84)):
        df = frame01(n=600, seed=k)
        df["p"] = np.where(rng.random(600) < right, df["y"], 1 - df["y"])
        sides.append(str(tmp_path / f"{k}.csv"))
        df.to_csv(sides[-1], index=False)
    old, now = sides
    ref = ["reference", "--data", old, "--label", "y", "--prediction", "p", "--out"]
    for answer in ("yes", "no"):
        path = str(tmp_path / f"{answer}.json.gz")
        assert main([*ref, path, "--trained-on", answer]) == 0
        assert "Did the model learn" not in capsys.readouterr().err
        assert vm.Reference.load(path).dataset.trained_on is (answer == "yes")
        run = ["run", "--current", now, "--reference", old, "--label", "y", "--prediction", "p"]
        out = tmp_path / f"{answer}.json"
        main([*run, "--suite", "performance", "--trained-on", answer, "--json", str(out)])
        found = {c["id"]: c for c in json.loads(out.read_text())["checks"]}["ClassificationQuality"]
        said = found["status"], found["original_status"]
        assert said == (("warn", "fail") if answer == "yes" else ("fail", ""))
        if answer == "yes":  # the monitor counts it when you say so
            watch = ["monitor", "--reference", path, "--current", now, "--html", str(out)]
            for name, more in (("a", []), ("b", ["--escalate", "2"])):
                history = ["--history", str(tmp_path / name)]
                for day in ("2026-01-01", "2026-01-02"):
                    main([*watch, *history, "--at", day, *more])
                told = "2 batches in a row" in capsys.readouterr().out
                assert told == bool(more)
    assert main([*ref, str(tmp_path / "x.json.gz")]) == 0
    assert "Did the model learn from these rows" in capsys.readouterr().err

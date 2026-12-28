"""The command line."""

import json
from pathlib import Path

import numpy as np
import pytest

import validmetrics as vm
from samples import frame01, weekly
from validmetrics.cli import main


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
    "ending,sep,said",
    [
        ("csv", ";", "a semicolon between its columns. Save it with a comma"),
        ("csv", "\t", "a tab between its columns. Save it with a comma"),
        ("tsv", ",", "a comma between its columns. Save it with a tab"),
    ],
)
def test_cli_says_when_a_file_has_another_separator(ending, sep, said, tmp_path, capsys):
    path = tmp_path / f"data.{ending}"
    frame01().to_csv(path, index=False, sep=sep, decimal="," if sep == ";" else ".")
    assert main(["run", "--current", str(path), "--label", "y"]) == 2
    assert said in capsys.readouterr().err
    frame01()[["a"]].to_csv(path, index=False)  # one column alone is fine
    assert main(["run", "--current", str(path), "--suite", "integrity"]) == 0


@pytest.mark.parametrize("ending", ["csv", "tsv"])
def test_cli_says_when_two_columns_have_one_name(ending, tmp_path, capsys):
    """pandas calls the second one "label.1". Then the first one decided, whichever was right."""
    path, sep = tmp_path / f"twice.{ending}", {"csv": ",", "tsv": "\t"}[ending]

    def run(*names):
        rows = [names, *([str(i), str(i % 2), str(1 - i % 2), str(i % 2)] for i in range(200))]
        path.write_text("\n".join(map(sep.join, rows)), encoding="utf-8-sig")
        args = ["run", "--current", str(path), "--label", "label", "--prediction", "p"]
        return main([*args, "--suite", "performance"]), capsys.readouterr().err

    for names in (("x", "label", "label", "p"), ("x", '"label"', "label", "p")):
        code, said = run(*names)
        assert code == 2 and "more than one column called 'label'" in said
    assert run("x", "label", "Label", "p") == run("", "label", "", "p") == (0, "")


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

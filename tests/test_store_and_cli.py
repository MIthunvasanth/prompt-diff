import json

from typer.testing import CliRunner

from pdrift.cli import _compare, app
from pdrift.store import CaseResult, Snapshot, read_snapshot, write_snapshot

runner = CliRunner()


def _snap(suite, cases, h="hash"):
    return Snapshot(
        suite=suite,
        created_at="2026-01-01T00:00:00+00:00",
        function_source_hash=h,
        cases=[CaseResult(**c) for c in cases],
    )


def test_write_snapshot_is_sorted_and_utf8(tmp_path):
    snap = _snap(
        "s",
        [{"id": "1", "input": "café", "output": "CAFÉ", "latency_ms": 1.0, "status": "ok"}],
    )
    path = tmp_path / "baseline.json"
    write_snapshot(path, snap)
    text = path.read_text(encoding="utf-8")
    data = json.loads(text)
    # sorted keys at top level
    assert list(data.keys()) == sorted(data.keys())
    assert data["cases"][0]["output"] == "CAFÉ"
    # round-trips
    assert read_snapshot(path).cases[0].output == "CAFÉ"


def test_compare_verdicts():
    base = _snap(
        "s",
        [
            {"id": "same", "input": "a", "output": "A", "latency_ms": 1, "status": "ok"},
            {"id": "diff", "input": "b", "output": "B", "latency_ms": 1, "status": "ok"},
            {"id": "gone", "input": "c", "output": "C", "latency_ms": 1, "status": "ok"},
        ],
    )
    cur = _snap(
        "s",
        [
            {"id": "same", "input": "a", "output": "A", "latency_ms": 1, "status": "ok"},
            {"id": "diff", "input": "b", "output": "Z", "latency_ms": 1, "status": "ok"},
            {"id": "fresh", "input": "d", "output": "D", "latency_ms": 1, "status": "ok"},
            {"id": "boom", "input": "e", "output": "<error: x>", "latency_ms": 1, "status": "error"},
        ],
    )
    verdicts = dict(_compare(base, cur))
    assert verdicts["same"] == "identical"
    assert verdicts["diff"] == "changed"
    assert verdicts["fresh"] == "new case"
    assert verdicts["gone"] == "missing case"
    assert verdicts["boom"] == "error"


def test_compare_no_baseline_all_new():
    cur = _snap(
        "s",
        [{"id": "1", "input": "a", "output": "A", "latency_ms": 1, "status": "ok"}],
    )
    assert dict(_compare(None, cur))["1"] == "new case"


def _demo_files(tmp_path):
    suite = tmp_path / "pdrift_x.py"
    suite.write_text(
        "from pdrift import case\n\n"
        '@case(inputs="x.jsonl")\n'
        "def x(input):\n"
        "    return input.upper()\n",
        encoding="utf-8",
    )
    (tmp_path / "x.jsonl").write_text(
        '{"id": "1", "input": "a"}\n{"id": "2", "input": "b"}\n', encoding="utf-8"
    )


def test_cli_snapshot_then_check_identical(tmp_path, monkeypatch):
    _demo_files(tmp_path)
    monkeypatch.chdir(tmp_path)

    r1 = runner.invoke(app, ["snapshot", str(tmp_path)])
    assert r1.exit_code == 0, r1.output
    assert (tmp_path / ".pdrift" / "x" / "baseline.json").exists()

    r2 = runner.invoke(app, ["check", str(tmp_path)])
    assert r2.exit_code == 0, r2.output
    assert "identical" in r2.output


def test_cli_check_detects_change_and_accept(tmp_path, monkeypatch):
    _demo_files(tmp_path)
    monkeypatch.chdir(tmp_path)

    assert runner.invoke(app, ["snapshot", str(tmp_path)]).exit_code == 0

    # Change the target: uppercase -> lowercase.
    (tmp_path / "pdrift_x.py").write_text(
        "from pdrift import case\n\n"
        '@case(inputs="x.jsonl")\n'
        "def x(input):\n"
        "    return input.lower()\n",
        encoding="utf-8",
    )

    r_changed = runner.invoke(app, ["check", str(tmp_path)])
    assert r_changed.exit_code == 1
    assert "changed" in r_changed.output

    assert runner.invoke(app, ["accept", str(tmp_path)]).exit_code == 0

    r_ok = runner.invoke(app, ["check", str(tmp_path)])
    assert r_ok.exit_code == 0
    assert "identical" in r_ok.output

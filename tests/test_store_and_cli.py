import hashlib
import json

import numpy as np
import pytest
from typer.testing import CliRunner

from pdrift.cli import _compare, app
from pdrift.store import (
    CaseResult,
    Snapshot,
    SnapshotSchemaError,
    read_snapshot,
    write_snapshot,
)

runner = CliRunner()


def _snap(suite, cases, h="hash"):
    return Snapshot(
        suite=suite,
        created_at="2026-01-01T00:00:00+00:00",
        function_source_hash=h,
        cases=[CaseResult(**c) for c in cases],
    )


def _case(cid, outputs, status="ok", input="x"):
    return {"id": cid, "input": input, "outputs": outputs,
            "latency_ms": 1.0, "status": status}


def fake_embed(texts):
    """Deterministic pseudo-random vectors; same text -> same vector,
    different texts -> near-orthogonal (centered hash bytes)."""
    vecs = []
    for t in texts:
        digest = hashlib.sha256(t.encode("utf-8")).digest()
        v = np.frombuffer(digest, dtype=np.uint8).astype(np.float64) - 127.5
        vecs.append(v)
    return np.array(vecs)


def angle_embed_factory(angles):
    """Embed via known angles so cosine similarities are exact by construction."""

    def f(texts):
        return np.array([[np.cos(angles[t]), np.sin(angles[t])] for t in texts])

    return f


# --- store ------------------------------------------------------------------


def test_write_snapshot_sorted_utf8_and_rounded(tmp_path):
    snap = _snap(
        "s",
        [{"id": "1", "input": "café", "outputs": ["CAFÉ"],
          "latency_ms": 1.23456789, "status": "ok",
          "similarity": 0.987654321, "noise_floor": 0.912345678}],
    )
    path = tmp_path / "baseline.json"
    write_snapshot(path, snap)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert list(data.keys()) == sorted(data.keys())
    assert data["schema_version"] == 2
    assert data["cases"][0]["outputs"] == ["CAFÉ"]
    assert data["cases"][0]["latency_ms"] == 1.23
    assert data["cases"][0]["similarity"] == 0.9877
    assert data["cases"][0]["noise_floor"] == 0.9123
    assert read_snapshot(path).cases[0].outputs == ["CAFÉ"]


def test_read_snapshot_missing_schema_version(tmp_path):
    old = {"suite": "s", "created_at": "x", "function_source_hash": "h", "cases": []}
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(SnapshotSchemaError, match="missing 'schema_version'"):
        read_snapshot(path)


def test_read_snapshot_v1_tells_user_to_resnapshot(tmp_path):
    v1 = {
        "schema_version": 1,
        "suite": "s",
        "created_at": "x",
        "function_source_hash": "h",
        "cases": [{"id": "1", "input": "a", "output": "A",
                   "latency_ms": 1.0, "status": "ok"}],
    }
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(v1), encoding="utf-8")
    with pytest.raises(SnapshotSchemaError, match="Re-run `pdrift snapshot`"):
        read_snapshot(path)


def test_read_snapshot_unknown_schema_version(tmp_path):
    data = {"schema_version": 99, "suite": "s", "created_at": "x",
            "function_source_hash": "h", "cases": []}
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SnapshotSchemaError, match="schema_version 99"):
        read_snapshot(path)


# --- compare: text + noise floor ---------------------------------------------


def test_compare_basic_verdicts():
    base = _snap("s", [
        _case("same", ["A"]),
        _case("diff", ["B"]),
        _case("gone", ["C"]),
    ])
    cur = _snap("s", [
        _case("same", ["A"]),
        _case("diff", ["Z"]),
        _case("fresh", ["D"]),
        _case("boom", ["<error: x>"], status="error"),
    ])
    rows = {r.id: r for r in _compare(base, cur, embed_fn=fake_embed)}
    assert rows["same"].verdict == "identical"
    assert rows["same"].similarity == 1.0
    assert rows["diff"].verdict == "meaningful"  # near-orthogonal fake vectors
    assert rows["fresh"].verdict == "new case"
    assert rows["gone"].verdict == "missing case"
    assert rows["boom"].verdict == "error"


def test_exact_match_to_any_sample_is_identical():
    base = _snap("s", [_case("1", ["A", "B", "C"])])
    cur = _snap("s", [_case("1", ["C"])])
    rows = _compare(base, cur, embed_fn=fake_embed)
    assert rows[0].verdict == "identical"


def test_noise_floor_rescues_within_noise_change():
    # Baseline samples at angles 0 and 0.6 -> floor = cos(0.6) ~ 0.825,
    # below the 0.90 threshold. Current at 1.0 -> best sim = cos(0.4) ~ 0.921.
    # Slice 2 logic would pass anyway; the interesting case is current at 0.75:
    # best = cos(0.15) ~ 0.989 -> trivial, and current at 1.35:
    # best = cos(0.75) ~ 0.732 < min(0.825, 0.9) -> meaningful.
    angles = {"S0": 0.0, "S6": 0.6, "NEAR": 0.75, "FAR": 1.35, "MID": 1.0}
    embed = angle_embed_factory(angles)

    base = _snap("s", [_case("1", ["S0", "S6"])])

    rows = _compare(base, _snap("s", [_case("1", ["MID"])]),
                    threshold=0.90, embed_fn=embed)
    # cos(0.4)=0.921 >= bar min(0.825, 0.9): trivial DESPITE being within
    # threshold anyway; key point is bar = 0.825 not 0.9.
    assert rows[0].verdict == "trivial"
    assert rows[0].noise_floor == pytest.approx(np.cos(0.6), abs=1e-6)

    # 0.877 = cos(0.35)? no: best for NEAR is cos(0.75-0.6)=cos(0.15)=0.989.
    rows = _compare(base, _snap("s", [_case("1", ["NEAR"])]),
                    threshold=0.99, embed_fn=embed)
    # Slice 2 logic at threshold 0.99 would flag it (0.989 < 0.99), but the
    # noise floor lowers the bar to 0.825 -> trivial. False positive averted.
    assert rows[0].verdict == "trivial"

    rows = _compare(base, _snap("s", [_case("1", ["FAR"])]),
                    threshold=0.90, embed_fn=embed)
    # best = cos(1.35-0.6) ~ 0.732 < min(0.825, 0.90) -> meaningful.
    assert rows[0].verdict == "meaningful"
    assert rows[0].similarity == pytest.approx(np.cos(0.75), abs=1e-6)
    assert rows[0].noise_floor == pytest.approx(np.cos(0.6), abs=1e-6)


def test_single_sample_falls_back_to_threshold():
    angles = {"BASE": 0.0, "CLOSE": 0.2, "FAR": 1.4}
    embed = angle_embed_factory(angles)
    base = _snap("s", [_case("c", ["BASE"]), _case("f", ["BASE"])])
    cur = _snap("s", [_case("c", ["CLOSE"]), _case("f", ["FAR"])])
    rows = {r.id: r for r in _compare(base, cur, threshold=0.90, embed_fn=embed)}
    assert rows["c"].verdict == "trivial"       # cos(0.2) ~ 0.980
    assert rows["c"].noise_floor is None
    assert rows["f"].verdict == "meaningful"    # cos(1.4) ~ 0.170


def test_compare_identical_skips_embedding():
    calls = []

    def counting_embed(texts):
        calls.append(list(texts))
        return fake_embed(texts)

    snap = _snap("s", [_case("1", ["A"])])
    _compare(snap, snap, embed_fn=counting_embed)
    assert calls == []


# --- compare: JSON structural path -------------------------------------------


def _j(obj):
    return json.dumps(obj, sort_keys=True)


def test_json_structural_change_is_meaningful_no_embedding():
    calls = []

    def counting_embed(texts):
        calls.append(list(texts))
        return fake_embed(texts)

    base = _snap("s", [_case("1", [_j({"a": 1, "b": {"c": "x"}})])])
    cur = _snap("s", [_case("1", [_j({"a": 1, "b": {"c": "y"}})])])
    rows = _compare(base, cur, embed_fn=counting_embed)
    assert rows[0].verdict == "meaningful"
    assert [(c.kind, c.path) for c in rows[0].json_changes] == [("changed", "b.c")]
    assert calls == []  # short string values: no embedding needed


def test_json_reordered_keys_identical():
    base = _snap("s", [_case("1", ['{"a": 1, "b": 2}'])])
    cur = _snap("s", [_case("1", ['{"b": 2, "a": 1}'])])
    rows = _compare(base, cur, embed_fn=fake_embed)
    assert rows[0].verdict == "identical"


def test_json_long_string_value_uses_embedding():
    long_a = "The quick brown fox jumps over the lazy dog near the river bank."
    long_b = "A speedy brown fox leaps over a sleepy dog close to the riverside."

    def same_direction_embed(texts):
        return np.array([[1.0, 0.0] for _ in texts])  # sim always 1.0

    base = _snap("s", [_case("1", [_j({"bio": long_a, "plan": "pro"})])])
    cur = _snap("s", [_case("1", [_j({"bio": long_b, "plan": "pro"})])])
    rows = _compare(base, cur, threshold=0.9, embed_fn=same_direction_embed)
    assert rows[0].verdict == "trivial"  # only change is a trivial long string
    ch = rows[0].json_changes[0]
    assert ch.similarity == pytest.approx(1.0)
    assert ch.trivial

    def orthogonal_embed(texts):
        vecs = [[1.0, 0.0], [0.0, 1.0]]
        return np.array([vecs[i % 2] for i in range(len(texts))])

    rows = _compare(base, cur, threshold=0.9, embed_fn=orthogonal_embed)
    assert rows[0].verdict == "meaningful"


def test_json_pure_reorder_is_identical():
    base = _snap("s", [_case("1", [_j({"topics": ["a", "b", "c"]})])])
    cur = _snap("s", [_case("1", [_j({"topics": ["c", "a", "b"]})])])
    rows = _compare(base, cur, embed_fn=fake_embed)
    assert rows[0].verdict == "identical"


def test_json_reorder_plus_trivial_long_string_is_trivial():
    # issue #2: only-trivial sub-changes must bucket as TRIVIAL, not MEANINGFUL
    long_a = "The report covers quarterly revenue growth across all three regions in detail."
    long_b = "Quarterly revenue growth in all three regions is covered in detail by the report."

    def same_direction_embed(texts):
        return np.array([[1.0, 0.0] for _ in texts])  # sim always 1.0

    base = _snap("s", [_case("1", [_j({"topics": ["a", "b", "c"], "summary": long_a})])])
    cur = _snap("s", [_case("1", [_j({"topics": ["c", "b", "a"], "summary": long_b})])])
    rows = _compare(base, cur, threshold=0.9, embed_fn=same_direction_embed)
    assert rows[0].verdict == "trivial"


def test_json_key_removed_is_meaningful_even_with_trivial_strings():
    base = _snap("s", [_case("1", [_j({"a": "x" * 50, "b": 1})])])
    cur = _snap("s", [_case("1", [_j({"a": "y" * 50})])])

    def same_direction_embed(texts):
        return np.array([[1.0, 0.0] for _ in texts])

    rows = _compare(base, cur, threshold=0.9, embed_fn=same_direction_embed)
    assert rows[0].verdict == "meaningful"  # removed key trumps trivial string
    kinds = {(c.kind, c.path) for c in rows[0].json_changes}
    assert ("removed", "b") in kinds


# --- CLI --------------------------------------------------------------------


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


@pytest.fixture(autouse=True)
def _no_real_model(monkeypatch):
    """CLI tests must never download/load the real embedding model."""
    monkeypatch.setattr(
        "pdrift.embed.embed_texts", lambda texts, model_name=None: fake_embed(texts)
    )


def test_cli_snapshot_samples_flag(tmp_path, monkeypatch):
    _demo_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    r = runner.invoke(app, ["snapshot", str(tmp_path), "--samples", "3"])
    assert r.exit_code == 0, r.output
    base = read_snapshot(tmp_path / ".pdrift" / "x" / "baseline.json")
    assert all(len(c.outputs) == 3 for c in base.cases)


def test_cli_snapshot_then_check_identical(tmp_path, monkeypatch):
    _demo_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["snapshot", str(tmp_path)]).exit_code == 0
    r = runner.invoke(app, ["check", str(tmp_path)])
    assert r.exit_code == 0, r.output


def test_cli_check_detects_change_and_accept(tmp_path, monkeypatch):
    _demo_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["snapshot", str(tmp_path)]).exit_code == 0

    (tmp_path / "pdrift_x.py").write_text(
        "from pdrift import case\n\n"
        '@case(inputs="x.jsonl")\n'
        "def x(input):\n"
        "    return input.lower()\n",
        encoding="utf-8",
    )

    r_changed = runner.invoke(app, ["check", str(tmp_path)])
    assert r_changed.exit_code == 1
    assert "meaningful" in r_changed.output

    latest = read_snapshot(tmp_path / ".pdrift" / "x" / "latest.json")
    assert all(c.similarity is not None for c in latest.cases)

    assert runner.invoke(app, ["accept", str(tmp_path)]).exit_code == 0
    base = read_snapshot(tmp_path / ".pdrift" / "x" / "baseline.json")
    assert all(c.similarity is None for c in base.cases)

    r_ok = runner.invoke(app, ["check", str(tmp_path)])
    assert r_ok.exit_code == 0, r_ok.output


def test_cli_toml_per_suite_threshold_shown(tmp_path, monkeypatch):
    _demo_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pdrift.toml").write_text(
        "threshold = 0.8\n\n[suite.x]\nthreshold = 0.55\n", encoding="utf-8"
    )
    assert runner.invoke(app, ["snapshot", str(tmp_path)]).exit_code == 0
    r = runner.invoke(app, ["check", str(tmp_path)])
    assert r.exit_code == 0, r.output
    assert "threshold 0.55" in r.output
    assert "[suite.x]" in r.output


def test_cli_flag_overrides_toml(tmp_path, monkeypatch):
    _demo_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pdrift.toml").write_text("[suite.x]\nthreshold = 0.55\n", encoding="utf-8")
    assert runner.invoke(app, ["snapshot", str(tmp_path)]).exit_code == 0
    r = runner.invoke(app, ["check", str(tmp_path), "--threshold", "0.75"])
    assert r.exit_code == 0, r.output
    assert "threshold 0.75 (source: flag)" in r.output


NASTY = "non‑breaking ‘curly’ “quotes” — dash \U0001f600"


def test_check_report_survives_cp1252(tmp_path, monkeypatch):
    """issue #1: full report (summary + meaningful diff table) through a
    strictly cp1252-encoded stream must degrade, never raise."""
    import io

    from rich.console import Console

    from pdrift import cli as cli_mod

    (tmp_path / "pdrift_x.py").write_text(
        "from pdrift import case\n\n"
        '@case(inputs="x.jsonl")\n'
        "def x(input):\n"
        f"    return {NASTY!r} + input\n",
        encoding="utf-8",
    )
    (tmp_path / "x.jsonl").write_text('{"id": "1", "input": "a"}\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["snapshot", str(tmp_path)]).exit_code == 0

    # Change the output so the meaningful detail table (with the side-by-side
    # unicode diff) renders too.
    (tmp_path / "pdrift_x.py").write_text(
        "from pdrift import case\n\n"
        '@case(inputs="x.jsonl")\n'
        "def x(input):\n"
        f"    return input + {NASTY!r}\n",
        encoding="utf-8",
    )

    buf = io.BytesIO()
    strict = io.TextIOWrapper(buf, encoding="cp1252", errors="strict", newline="")
    # Prove the stream really is strict: raw write of the payload raises.
    with pytest.raises(UnicodeEncodeError):
        strict.write(NASTY)

    safe_console = Console(file=cli_mod._SafeStream(strict), width=100)
    monkeypatch.setattr(cli_mod, "console", safe_console)
    r = runner.invoke(app, ["check", str(tmp_path)], catch_exceptions=False)
    assert r.exit_code == 1  # meaningful drift, but no crash
    strict.flush()
    out = buf.getvalue().decode("cp1252")
    assert "meaningful" in out  # report actually rendered


def test_suite_names_not_truncated(tmp_path, monkeypatch):
    """issue #3: `summarizer` and `summarizer_json` distinguishable in tables."""
    (tmp_path / "pdrift_two.py").write_text(
        "from pdrift import case\n\n"
        '@case(inputs="a.jsonl")\n'
        "def summarizer(input):\n"
        "    return input.upper()\n\n"
        '@case(inputs="a.jsonl")\n'
        "def summarizer_json(input):\n"
        "    return input.lower()\n",
        encoding="utf-8",
    )
    (tmp_path / "a.jsonl").write_text('{"id": "1", "input": "Xy"}\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["snapshot", str(tmp_path)]).exit_code == 0
    r = runner.invoke(app, ["check", str(tmp_path)])
    assert r.exit_code == 0, r.output
    assert "summarizer_json" in r.output


def test_cli_check_v1_baseline_schema_error(tmp_path, monkeypatch):
    _demo_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["snapshot", str(tmp_path)]).exit_code == 0

    bpath = tmp_path / ".pdrift" / "x" / "baseline.json"
    data = json.loads(bpath.read_text(encoding="utf-8"))
    data["schema_version"] = 1
    for c in data["cases"]:
        c["output"] = c.pop("outputs")[0]
    bpath.write_text(json.dumps(data), encoding="utf-8")

    r = runner.invoke(app, ["check", str(tmp_path)])
    assert r.exit_code == 1
    assert "Re-run" in r.output and "snapshot" in r.output

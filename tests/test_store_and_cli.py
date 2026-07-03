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


def fake_embed(texts):
    """Deterministic pseudo-random unit-ish vectors; same text -> same vector,
    different texts -> near-orthogonal (centered hash bytes)."""
    vecs = []
    for t in texts:
        digest = hashlib.sha256(t.encode("utf-8")).digest()
        v = np.frombuffer(digest, dtype=np.uint8).astype(np.float64) - 127.5
        vecs.append(v)
    return np.array(vecs)


# --- store ------------------------------------------------------------------


def test_write_snapshot_sorted_utf8_and_rounded(tmp_path):
    snap = _snap(
        "s",
        [{"id": "1", "input": "café", "output": "CAFÉ",
          "latency_ms": 1.23456789, "status": "ok", "similarity": 0.987654321}],
    )
    path = tmp_path / "baseline.json"
    write_snapshot(path, snap)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert list(data.keys()) == sorted(data.keys())
    assert data["schema_version"] == 1
    assert data["cases"][0]["output"] == "CAFÉ"
    assert data["cases"][0]["latency_ms"] == 1.23
    assert data["cases"][0]["similarity"] == 0.9877
    assert read_snapshot(path).cases[0].output == "CAFÉ"


def test_read_snapshot_missing_schema_version(tmp_path):
    # Slice 1 format: no schema_version key.
    old = {
        "suite": "s",
        "created_at": "2026-01-01T00:00:00+00:00",
        "function_source_hash": "h",
        "cases": [],
    }
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(SnapshotSchemaError, match="missing 'schema_version'"):
        read_snapshot(path)


def test_read_snapshot_unknown_schema_version(tmp_path):
    data = {
        "schema_version": 99,
        "suite": "s",
        "created_at": "x",
        "function_source_hash": "h",
        "cases": [],
    }
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SnapshotSchemaError, match="schema_version 99"):
        read_snapshot(path)


# --- compare ----------------------------------------------------------------


def test_compare_verdicts_with_embeddings():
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
    rows = {r.id: r for r in _compare(base, cur, embed_fn=fake_embed)}
    assert rows["same"].verdict == "identical"
    assert rows["same"].similarity == 1.0
    assert rows["diff"].verdict == "meaningful"  # near-orthogonal fake vectors
    assert rows["diff"].similarity is not None
    assert rows["fresh"].verdict == "new case"
    assert rows["gone"].verdict == "missing case"
    assert rows["boom"].verdict == "error"


def test_compare_threshold_buckets_trivial_vs_meaningful():
    theta = {"BASE": 0.0, "CLOSE": 0.2, "FAR": 1.4}

    def angle_embed(texts):
        return np.array([[np.cos(theta[t]), np.sin(theta[t])] for t in texts])

    base = _snap(
        "s",
        [
            {"id": "c", "input": "x", "output": "BASE", "latency_ms": 1, "status": "ok"},
            {"id": "f", "input": "y", "output": "BASE", "latency_ms": 1, "status": "ok"},
        ],
    )
    cur = _snap(
        "s",
        [
            {"id": "c", "input": "x", "output": "CLOSE", "latency_ms": 1, "status": "ok"},
            {"id": "f", "input": "y", "output": "FAR", "latency_ms": 1, "status": "ok"},
        ],
    )
    rows = {r.id: r for r in _compare(base, cur, threshold=0.90, embed_fn=angle_embed)}
    assert rows["c"].verdict == "trivial"      # cos(0.2) ~ 0.980
    assert rows["f"].verdict == "meaningful"   # cos(1.4) ~ 0.170

    # Same data, stricter threshold: the close one flips to meaningful.
    rows = {r.id: r for r in _compare(base, cur, threshold=0.99, embed_fn=angle_embed)}
    assert rows["c"].verdict == "meaningful"
    # And permissive threshold lets both pass as trivial.
    rows = {r.id: r for r in _compare(base, cur, threshold=0.10, embed_fn=angle_embed)}
    assert rows["c"].verdict == "trivial"
    assert rows["f"].verdict == "trivial"


def test_compare_identical_skips_embedding():
    calls = []

    def counting_embed(texts):
        calls.append(list(texts))
        return fake_embed(texts)

    snap = _snap(
        "s",
        [{"id": "1", "input": "a", "output": "A", "latency_ms": 1, "status": "ok"}],
    )
    _compare(snap, snap, embed_fn=counting_embed)
    assert calls == []


def test_compare_no_baseline_all_new():
    cur = _snap(
        "s",
        [{"id": "1", "input": "a", "output": "A", "latency_ms": 1, "status": "ok"}],
    )
    rows = _compare(None, cur, embed_fn=fake_embed)
    assert rows[0].verdict == "new case"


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
    monkeypatch.setattr("pdrift.embed.embed_texts", fake_embed)


def test_cli_snapshot_then_check_identical(tmp_path, monkeypatch):
    _demo_files(tmp_path)
    monkeypatch.chdir(tmp_path)

    r1 = runner.invoke(app, ["snapshot", str(tmp_path)])
    assert r1.exit_code == 0, r1.output
    assert (tmp_path / ".pdrift" / "x" / "baseline.json").exists()

    r2 = runner.invoke(app, ["check", str(tmp_path)])
    assert r2.exit_code == 0, r2.output


def test_cli_check_detects_change_and_accept(tmp_path, monkeypatch):
    _demo_files(tmp_path)
    monkeypatch.chdir(tmp_path)

    assert runner.invoke(app, ["snapshot", str(tmp_path)]).exit_code == 0

    # Change the target: uppercase -> lowercase. Fake vectors are
    # near-orthogonal for distinct texts, so this lands as meaningful.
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

    # latest.json carries the similarity scores.
    latest = read_snapshot(tmp_path / ".pdrift" / "x" / "latest.json")
    assert all(c.similarity is not None for c in latest.cases)

    # Embedding cache was written.
    assert (tmp_path / ".pdrift" / "x" / "embeddings.npy").exists()

    assert runner.invoke(app, ["accept", str(tmp_path)]).exit_code == 0
    # Accepted baseline has similarity cleared.
    base = read_snapshot(tmp_path / ".pdrift" / "x" / "baseline.json")
    assert all(c.similarity is None for c in base.cases)

    r_ok = runner.invoke(app, ["check", str(tmp_path)])
    assert r_ok.exit_code == 0, r_ok.output


def test_cli_check_threshold_flag(tmp_path, monkeypatch):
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
    # Threshold 0 (well, near-0): everything non-identical becomes trivial -> exit 0.
    r = runner.invoke(app, ["check", str(tmp_path), "--threshold", "-1.0"])
    assert r.exit_code == 0, r.output
    assert "trivial" in r.output


def test_cli_check_old_baseline_schema_error(tmp_path, monkeypatch):
    _demo_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["snapshot", str(tmp_path)]).exit_code == 0

    # Rewrite the baseline in Slice 1 format (no schema_version).
    bpath = tmp_path / ".pdrift" / "x" / "baseline.json"
    data = json.loads(bpath.read_text(encoding="utf-8"))
    del data["schema_version"]
    bpath.write_text(json.dumps(data), encoding="utf-8")

    r = runner.invoke(app, ["check", str(tmp_path)])
    assert r.exit_code == 1
    assert "schema_version" in r.output

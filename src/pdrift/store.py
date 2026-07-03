"""Snapshot store: pydantic schema + read/write of baseline/latest JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Union

from pydantic import BaseModel

# Where snapshots live, relative to the current working directory.
PDRIFT_DIR = Path(".pdrift")

# Bump when the snapshot JSON layout changes incompatibly.
# v1: single `output: str` per case. v2: multi-sample `outputs: list[str]`.
SCHEMA_VERSION = 2


class SnapshotSchemaError(ValueError):
    """Raised when a snapshot file's schema version is missing or unsupported."""


class CaseResult(BaseModel):
    """One executed case."""

    id: str
    input: Union[str, dict]
    # All sampled outputs for this case (N = --samples at snapshot time,
    # always 1 for check runs).
    outputs: list[str]
    # Mean wall-clock latency across samples.
    latency_ms: float
    status: str  # "ok" | "error"
    # Similarity of the check output vs the *closest* baseline sample.
    # None when not compared (snapshot runs, errors, new/missing cases).
    similarity: Optional[float] = None
    # Minimum pairwise similarity among the baseline samples (needs >= 2
    # samples). Filled in by `pdrift check`, None otherwise.
    noise_floor: Optional[float] = None


class Snapshot(BaseModel):
    """A full run of one suite (used for both baseline.json and latest.json)."""

    schema_version: int = SCHEMA_VERSION
    suite: str
    created_at: str
    function_source_hash: str
    cases: list[CaseResult]


def suite_dir(suite_name: str) -> Path:
    return PDRIFT_DIR / suite_name


def baseline_path(suite_name: str) -> Path:
    return suite_dir(suite_name) / "baseline.json"


def latest_path(suite_name: str) -> Path:
    return suite_dir(suite_name) / "latest.json"


def embeddings_path(suite_name: str) -> Path:
    return suite_dir(suite_name) / "embeddings.npy"


def write_snapshot(path: Path, snapshot: Snapshot) -> None:
    """Write a snapshot as pretty-printed JSON with sorted keys (clean diffs)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = snapshot.model_dump()
    for c in data["cases"]:
        # Full-precision floats churn git diffs for no benefit.
        c["latency_ms"] = round(c["latency_ms"], 2)
        for key in ("similarity", "noise_floor"):
            if c.get(key) is not None:
                c[key] = round(c[key], 4)
    text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def read_snapshot(path: Path) -> Snapshot:
    text = path.read_text(encoding="utf-8")
    data = json.loads(text)
    version = data.get("schema_version") if isinstance(data, dict) else None
    if version is None:
        raise SnapshotSchemaError(
            f"{path}: missing 'schema_version' - this snapshot was written by an "
            f"older pdrift (pre-schema format). Re-create it with `pdrift snapshot`."
        )
    if version == 1:
        raise SnapshotSchemaError(
            f"{path}: schema_version 1 (single-output format) - this pdrift "
            f"stores multi-sample baselines (schema_version {SCHEMA_VERSION}). "
            f"Re-run `pdrift snapshot` to regenerate it."
        )
    if version != SCHEMA_VERSION:
        raise SnapshotSchemaError(
            f"{path}: schema_version {version} is not supported by this pdrift "
            f"(supports {SCHEMA_VERSION}). Upgrade pdrift or re-create the "
            f"snapshot with `pdrift snapshot`."
        )
    return Snapshot.model_validate(data)

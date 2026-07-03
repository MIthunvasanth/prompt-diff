"""Snapshot store: pydantic schema + read/write of baseline/latest JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Union

from pydantic import BaseModel

# Where snapshots live, relative to the current working directory.
PDRIFT_DIR = Path(".pdrift")


class CaseResult(BaseModel):
    """One executed case."""

    id: str
    input: Union[str, dict]
    output: str
    latency_ms: float
    status: str  # "ok" | "error"


class Snapshot(BaseModel):
    """A full run of one suite (used for both baseline.json and latest.json)."""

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


def write_snapshot(path: Path, snapshot: Snapshot) -> None:
    """Write a snapshot as pretty-printed JSON with sorted keys (clean diffs)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = snapshot.model_dump()
    text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def read_snapshot(path: Path) -> Snapshot:
    text = path.read_text(encoding="utf-8")
    return Snapshot.model_validate_json(text)

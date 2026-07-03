"""pytest plugin: run pdrift drift checks as pytest items.

Activated only by ``pytest --pdrift`` — without the flag the plugin adds a CLI
option and returns immediately (zero overhead for normal runs).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pytest

_TRUNCATE_AT = 200


def pytest_addoption(parser):
    group = parser.getgroup("pdrift")
    group.addoption(
        "--pdrift",
        action="store_true",
        default=False,
        help="Collect pdrift suites and run drift checks as pytest tests.",
    )
    group.addoption(
        "--pdrift-path",
        action="store",
        default=".",
        help="Directory to discover pdrift suites in (default: current directory).",
    )


class DriftFailure(Exception):
    """A pdrift case drifted meaningfully (or errored / went missing)."""


class PdriftItem(pytest.Item):
    """One pdrift case surfaced as a pytest test."""

    def __init__(self, *, outcome: str, message: str = "", source: Optional[Path] = None, **kwargs):
        super().__init__(**kwargs)
        self.outcome = outcome  # "pass" | "fail" | "skip"
        self.message = message
        self.source = source or Path(".")

    def runtest(self):
        if self.outcome == "skip":
            pytest.skip(self.message)
        if self.outcome == "fail":
            raise DriftFailure(self.message)

    def repr_failure(self, excinfo):
        if isinstance(excinfo.value, DriftFailure):
            return str(excinfo.value)
        return super().repr_failure(excinfo)

    def reportinfo(self):
        return self.source, 0, self.name


def _trunc(text: Optional[str]) -> str:
    text = text or ""
    return text[:_TRUNCATE_AT] + "..." if len(text) > _TRUNCATE_AT else text


def _plain_change(change) -> str:
    import json as json_mod

    def short(value):
        return _trunc(json_mod.dumps(value, ensure_ascii=False))[:60]

    if change.kind == "removed":
        return f"- removed {change.path}"
    if change.kind == "added":
        return f"+ added {change.path}"
    if change.similarity is not None:
        return f"~ {change.path}: long string changed (sim {change.similarity:.4f})"
    return f"~ {change.path}: {short(change.old)} -> {short(change.new)}"


def _failure_message(suite_name: str, row) -> str:
    lines = [f"pdrift: suite '{suite_name}', case '{row.id}' -> {row.verdict.upper()}"]
    if row.similarity is not None:
        lines.append(f"  similarity:  {row.similarity:.4f} (vs closest baseline sample)")
    if row.noise_floor is not None:
        lines.append(f"  noise floor: {row.noise_floor:.4f}")
    if row.json_changes is not None:
        lines.extend(f"  {_plain_change(ch)}" for ch in row.json_changes)
    else:
        if row.base_output is not None:
            lines.append(f"  - {_trunc(row.base_output)}")
        if row.cur_output is not None:
            lines.append(f"  + {_trunc(row.cur_output)}")
    return "\n".join(lines)


def pytest_collection_modifyitems(session, config, items):
    if not config.getoption("--pdrift"):
        return

    # Heavy imports deferred so `pytest` without the flag stays light.
    from pdrift import config as config_mod
    from pdrift import embed as embed_mod
    from pdrift import store
    from pdrift.cli import ERROR, MEANINGFUL, MISSING, _compare
    from pdrift.decorator import get_registry
    from pdrift.runner import _load_cases, discover, run_suite
    from pdrift.store import SnapshotSchemaError, read_snapshot

    root = Path(config.getoption("--pdrift-path"))
    discover(root)
    cfg = config_mod.load_config()

    def add(name: str, outcome: str, message: str = "", source: Optional[Path] = None):
        items.append(
            PdriftItem.from_parent(
                session, name=name, outcome=outcome, message=message, source=source
            )
        )

    for suite_name, suite in get_registry().items():
        bpath = store.baseline_path(suite_name)
        if not bpath.exists():
            for c in _load_cases(suite.inputs_path):
                add(
                    f"pdrift:{suite_name}::{c['id']}",
                    "skip",
                    "run `pdrift snapshot` first (no baseline for this suite)",
                    suite.source_file,
                )
            continue

        try:
            baseline = read_snapshot(bpath)
        except SnapshotSchemaError as e:
            add(f"pdrift:{suite_name}", "fail", str(e), suite.source_file)
            continue

        thr, _ = config_mod.resolve("threshold", cfg, suite=suite_name)
        model, _ = config_mod.resolve("model", cfg, suite=suite_name)

        snap = run_suite(suite)
        cache = embed_mod.EmbeddingCache(store.embeddings_path(suite_name), model_name=model)
        rows = _compare(baseline, snap, threshold=float(thr), cache=cache, model_name=model)
        cache.save()

        for row in rows:
            item_name = f"pdrift:{suite_name}::{row.id}"
            if row.verdict in (MEANINGFUL, ERROR, MISSING):
                add(item_name, "fail", _failure_message(suite_name, row), suite.source_file)
            else:
                add(item_name, "pass", source=suite.source_file)

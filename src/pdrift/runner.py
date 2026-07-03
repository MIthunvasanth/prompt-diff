"""Suite discovery + execution."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from pdrift.decorator import Suite, get_registry
from pdrift.store import CaseResult, Snapshot

# File name patterns whose modules are imported during discovery.
DISCOVERY_GLOBS = ("pdrift_*.py", "test_*.py")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def source_hash(func) -> str:
    """sha256 of the target function's source, so prompt changes are detectable."""
    try:
        src = inspect.getsource(func)
    except (OSError, TypeError):
        src = repr(func)
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


def discover(path: str | Path = ".") -> None:
    """Import every file matching a discovery glob under ``path``.

    Importing triggers the @case decorators, which populate the registry.
    """
    root = Path(path).resolve()
    seen: set[Path] = set()
    files: list[Path] = []
    for pattern in DISCOVERY_GLOBS:
        for f in sorted(root.glob(pattern)):
            if f.is_file() and f not in seen:
                seen.add(f)
                files.append(f)

    for f in files:
        _import_file(f)


def _import_file(file: Path) -> None:
    # Compile straight from source rather than using SourceFileLoader, which can
    # serve a stale __pycache__ .pyc when a file is rewritten within the same
    # (coarse, on Windows) mtime tick -- exactly the "edit then re-check" flow.
    mod_name = f"pdrift_discovered_{file.stem}"
    # utf-8-sig: tolerate the BOM that Windows editors/PowerShell often prepend.
    source = file.read_text(encoding="utf-8-sig")
    code = compile(source, str(file), "exec")

    module = importlib.util.module_from_spec(
        importlib.util.spec_from_loader(mod_name, loader=None)
    )
    module.__file__ = str(file)
    sys.modules[mod_name] = module

    # Ensure the file's own directory is importable for sibling imports.
    parent = str(file.parent)
    added = False
    if parent not in sys.path:
        sys.path.insert(0, parent)
        added = True
    try:
        exec(code, module.__dict__)
    finally:
        if added:
            sys.path.remove(parent)


def _load_cases(inputs_path: Path) -> list[dict]:
    """Parse a JSONL file into a list of {id, input} dicts."""
    if not inputs_path.exists():
        raise FileNotFoundError(f"inputs file not found: {inputs_path}")

    cases: list[dict] = []
    # utf-8-sig: tolerate the BOM that Windows editors/PowerShell often prepend.
    text = inputs_path.read_text(encoding="utf-8-sig")
    line_no = 0
    for raw in text.splitlines():
        line_no += 1
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as e:
            raise ValueError(f"{inputs_path}:{line_no}: invalid JSON: {e}") from e
        if not isinstance(obj, dict) or "input" not in obj:
            raise ValueError(
                f"{inputs_path}:{line_no}: each line must be a JSON object with an 'input' key"
            )
        case_id = str(obj.get("id", line_no))
        cases.append({"id": case_id, "input": obj["input"]})
    return cases


def _run_case(func, inp, samples: int) -> tuple[list[str], float, str]:
    """Run one case `samples` times -> (outputs, mean latency ms, status)."""
    outputs: list[str] = []
    latencies: list[float] = []
    for _ in range(samples):
        start = time.perf_counter()
        try:
            out = func(inp)
        except Exception as e:  # target failure must not crash the run
            latencies.append((time.perf_counter() - start) * 1000.0)
            return [f"<error: {type(e).__name__}: {e}>"], _mean(latencies), "error"
        latencies.append((time.perf_counter() - start) * 1000.0)
        if not isinstance(out, str):
            return (
                [f"<error: output must be str, got {type(out).__name__}>"],
                _mean(latencies),
                "error",
            )
        outputs.append(out)
    return outputs, _mean(latencies), "ok"


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_suite(suite: Suite, samples: int = 1) -> Snapshot:
    """Execute all cases for one suite (`samples` runs each) -> Snapshot."""
    cases = _load_cases(suite.inputs_path)
    results: list[CaseResult] = []

    for c in cases:
        outputs, latency_ms, status = _run_case(suite.func, c["input"], samples)
        results.append(
            CaseResult(
                id=c["id"],
                input=c["input"],
                outputs=outputs,
                latency_ms=latency_ms,
                status=status,
            )
        )

    return Snapshot(
        suite=suite.name,
        created_at=_now_iso(),
        function_source_hash=source_hash(suite.func),
        cases=results,
    )


def run_all(path: str | Path = ".", samples: int = 1) -> dict[str, Snapshot]:
    """Discover suites under ``path`` and run them all."""
    discover(path)
    registry = get_registry()
    return {name: run_suite(suite, samples=samples) for name, suite in registry.items()}

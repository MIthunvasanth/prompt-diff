"""The @case decorator and the module-level suite registry."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

# Module-level registry. suite_name -> Suite. Populated at import time when a
# module containing @case-decorated functions is imported (e.g. by the runner's
# discovery step). The decorator itself never *runs* the target function.
_REGISTRY: dict[str, "Suite"] = {}


@dataclass
class Suite:
    """Metadata for one registered suite."""

    name: str
    func: Callable
    inputs_path: Path
    source_file: Path = field(default=Path("."))


def case(inputs: str | Path) -> Callable[[Callable], Callable]:
    """Register the decorated function as a suite.

    The suite name is the function name. ``inputs`` is a path to a JSONL file
    (one JSON object per line, each with an ``"input"`` key). The path is
    resolved relative to the file that defines the decorated function so suites
    are portable regardless of the current working directory.

    This decorator does not execute anything at import time; it only records
    metadata into the module-level registry.
    """

    def decorator(func: Callable) -> Callable:
        try:
            defining_file = Path(inspect.getfile(func)).resolve()
            base_dir = defining_file.parent
        except (TypeError, OSError):
            defining_file = Path(".").resolve()
            base_dir = defining_file

        inputs_path = Path(inputs)
        if not inputs_path.is_absolute():
            inputs_path = (base_dir / inputs_path).resolve()

        _REGISTRY[func.__name__] = Suite(
            name=func.__name__,
            func=func,
            inputs_path=inputs_path,
            source_file=defining_file,
        )
        return func

    return decorator


def get_registry() -> dict[str, Suite]:
    """Return the live registry mapping suite name -> Suite."""
    return _REGISTRY


def clear_registry() -> None:
    """Empty the registry (used by the runner between discovery passes/tests)."""
    _REGISTRY.clear()

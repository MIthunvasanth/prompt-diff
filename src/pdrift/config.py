"""pdrift.toml loading + option resolution.

Precedence: CLI flag > per-suite toml > global toml > built-in default.
This module stays import-light (no numpy/fastembed) — the CLI imports it eagerly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib

CONFIG_FILE = "pdrift.toml"

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

DEFAULTS: dict[str, Any] = {
    "threshold": 0.90,
    "samples": 1,
    "model": DEFAULT_MODEL,
}


def load_config(directory: Optional[Path] = None) -> dict:
    """Read pdrift.toml from `directory` (default: cwd). Missing file -> {}."""
    path = (directory or Path.cwd()) / CONFIG_FILE
    if not path.exists():
        return {}
    with path.open("rb") as f:
        return tomllib.load(f)


def resolve(
    key: str,
    cfg: dict,
    suite: Optional[str] = None,
    flag_value: Any = None,
) -> tuple[Any, str]:
    """Return (effective value, source label) for one option."""
    if flag_value is not None:
        return flag_value, "flag"
    if suite is not None:
        suite_cfg = cfg.get("suite", {}).get(suite, {})
        if key in suite_cfg:
            return suite_cfg[key], f"pdrift.toml [suite.{suite}]"
    if key in cfg:
        return cfg[key], "pdrift.toml"
    return DEFAULTS[key], "default"

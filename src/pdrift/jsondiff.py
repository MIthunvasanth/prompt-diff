"""Recursive structural diff for JSON outputs (dotted paths, list indices)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

# String values longer than this fall back to embedding similarity instead of
# being treated as a hard structural change.
LONG_STRING_LEN = 40


@dataclass
class Change:
    kind: str  # "added" | "removed" | "changed"
    path: str
    old: Any = None
    new: Any = None
    # For long-string value changes: cosine similarity and whether it clears
    # the threshold (filled in by the comparer, which owns the embedder).
    similarity: Optional[float] = None
    trivial: bool = False


def _join(path: str, key: Any) -> str:
    return f"{path}.{key}" if path else str(key)


def _index(path: str, i: int) -> str:
    return f"{path}[{i}]" if path else f"[{i}]"


def diff_json(old: Any, new: Any, path: str = "") -> list[Change]:
    """Compare two parsed-JSON values; return a flat list of changes."""
    changes: list[Change] = []
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new)):
            p = _join(path, key)
            if key not in new:
                changes.append(Change("removed", p, old=old[key]))
            elif key not in old:
                changes.append(Change("added", p, new=new[key]))
            else:
                changes.extend(diff_json(old[key], new[key], p))
    elif isinstance(old, list) and isinstance(new, list):
        for i in range(min(len(old), len(new))):
            changes.extend(diff_json(old[i], new[i], _index(path, i)))
        for i in range(len(new), len(old)):
            changes.append(Change("removed", _index(path, i), old=old[i]))
        for i in range(len(old), len(new)):
            changes.append(Change("added", _index(path, i), new=new[i]))
    else:
        # Scalars, or a type change (dict vs list vs scalar).
        if type(old) is not type(new) or old != new:
            changes.append(Change("changed", path or "(root)", old=old, new=new))
    return changes


def is_long_string_change(change: Change) -> bool:
    """True when both sides are strings and at least one exceeds the cutoff."""
    return (
        change.kind == "changed"
        and isinstance(change.old, str)
        and isinstance(change.new, str)
        and (len(change.old) > LONG_STRING_LEN or len(change.new) > LONG_STRING_LEN)
    )

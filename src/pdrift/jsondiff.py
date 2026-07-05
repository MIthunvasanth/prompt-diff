"""Recursive structural diff for JSON outputs (dotted paths, list indices)."""

from __future__ import annotations

from collections import Counter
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


_PRIMITIVES = (str, int, float, bool, type(None))


def _all_primitive(values: list) -> bool:
    return all(isinstance(v, _PRIMITIVES) for v in values)


def _multiset_diff(old: list, new: list, path: str) -> list["Change"]:
    """Order-insensitive diff for lists of primitives (issue #6).

    Reordering identical elements is not a change. Removed/added elements are
    paired into 'changed' entries where possible (a one-element swap reports
    exactly one change), leftovers become removed/added. Elements are keyed by
    (type name, value) so True != 1 and 1 != "1".
    """
    key = lambda v: (type(v).__name__, v)  # noqa: E731
    old_counts = Counter(key(v) for v in old)
    new_counts = Counter(key(v) for v in new)
    removed = sorted((old_counts - new_counts).elements(), key=repr)
    added = sorted((new_counts - old_counts).elements(), key=repr)

    marker = f"{path}[]" if path else "[]"
    changes: list[Change] = []
    pairs = min(len(removed), len(added))
    for i in range(pairs):
        changes.append(Change("changed", marker, old=removed[i][1], new=added[i][1]))
    changes.extend(Change("removed", marker, old=v) for _, v in removed[pairs:])
    changes.extend(Change("added", marker, new=v) for _, v in added[pairs:])
    return changes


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
        if _all_primitive(old) and _all_primitive(new):
            changes.extend(_multiset_diff(old, new, path))
        else:
            # Lists containing objects/nested structures stay positional:
            # dicts aren't hashable, and matching them up without a stable
            # identity is a guess — positional comparison keeps the diff
            # deterministic and the paths (items[2].name) meaningful.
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

"""Local embeddings (fastembed / ONNX), cosine similarity, and the on-disk cache.

This module is imported lazily by the CLI so `import pdrift` stays fast; the
fastembed model itself is loaded only on the first real embedding call.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import numpy as np

from pdrift.config import DEFAULT_MODEL

_models: dict[str, object] = {}

# Reserved cache key recording which model produced the cached vectors.
_MODEL_META_KEY = "__model__"


def text_hash(text: str) -> str:
    """sha256 of a text — the cache key for its embedding."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _get_model(model_name: str):
    if model_name not in _models:
        # Heavy import + ONNX model load — deferred until actually embedding.
        from fastembed import TextEmbedding

        _models[model_name] = TextEmbedding(model_name=model_name)
    return _models[model_name]


def embed_texts(texts: list[str], model_name: str = DEFAULT_MODEL) -> np.ndarray:
    """Embed a batch of texts -> (n, dim) float array."""
    return np.array(list(_get_model(model_name).embed(texts)))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class EmbeddingCache:
    """Persistent map of text_hash -> embedding vector.

    Stored as a pickled dict inside `.pdrift/<suite>/embeddings.npy` so repeated
    checks never re-embed unchanged outputs. A `path` of None gives a purely
    in-memory cache (used for ad-hoc comparisons and tests). Vectors from a
    different embedding model are discarded on load.
    """

    def __init__(self, path: Optional[Path] = None, model_name: Optional[str] = None):
        self.path = path
        self._data: dict[str, np.ndarray] = {}
        self._dirty = False
        if path is not None and path.exists():
            try:
                loaded = np.load(path, allow_pickle=True).item()
                if isinstance(loaded, dict):
                    self._data = loaded
            except Exception:
                # Corrupt/old cache: start fresh, it will be rebuilt.
                self._data = {}
        if model_name is not None:
            cached_model = self._data.get(_MODEL_META_KEY)
            if cached_model is not None and cached_model != model_name:
                self._data = {}  # different model: vectors are incomparable
            if self._data.get(_MODEL_META_KEY) != model_name:
                self._data[_MODEL_META_KEY] = model_name
                self._dirty = True

    def get(self, key: str) -> Optional[np.ndarray]:
        value = self._data.get(key)
        return None if key == _MODEL_META_KEY else value

    def put(self, key: str, vector: np.ndarray) -> None:
        self._data[key] = np.asarray(vector)
        self._dirty = True

    def save(self) -> None:
        if self.path is None or not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.path, np.array(self._data, dtype=object), allow_pickle=True)
        self._dirty = False

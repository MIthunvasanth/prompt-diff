import numpy as np

from pdrift.embed import EmbeddingCache, cosine, text_hash


def test_cosine():
    assert cosine(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == 1.0
    assert cosine(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 0.0
    assert cosine(np.array([0.0, 0.0]), np.array([1.0, 0.0])) == 0.0  # zero-safe


def test_text_hash_stable():
    assert text_hash("abc") == text_hash("abc")
    assert text_hash("abc") != text_hash("abd")
    assert len(text_hash("abc")) == 64


def test_cache_roundtrip(tmp_path):
    path = tmp_path / "embeddings.npy"
    c1 = EmbeddingCache(path)
    assert c1.get("k") is None
    vec = np.array([1.0, 2.0, 3.0])
    c1.put("k", vec)
    c1.save()
    assert path.exists()

    c2 = EmbeddingCache(path)
    assert np.array_equal(c2.get("k"), vec)


def test_cache_in_memory_without_path():
    c = EmbeddingCache()
    c.put("k", np.array([1.0]))
    c.save()  # no-op, must not raise
    assert c.get("k") is not None


def test_cache_corrupt_file_recovers(tmp_path):
    path = tmp_path / "embeddings.npy"
    path.write_text("not numpy at all", encoding="utf-8")
    c = EmbeddingCache(path)
    assert c.get("anything") is None


def test_cache_model_change_invalidates(tmp_path):
    path = tmp_path / "embeddings.npy"
    c1 = EmbeddingCache(path, model_name="model-a")
    c1.put("k", np.array([1.0]))
    c1.save()

    c2 = EmbeddingCache(path, model_name="model-a")
    assert c2.get("k") is not None  # same model: kept

    c3 = EmbeddingCache(path, model_name="model-b")
    assert c3.get("k") is None  # different model: discarded


def test_warm_cache_skips_embed_fn(tmp_path):
    """Second compare over the same texts must not call embed_fn."""
    from pdrift.cli import _compare
    from pdrift.store import CaseResult, Snapshot

    def snap(out):
        return Snapshot(
            suite="s",
            created_at="x",
            function_source_hash="h",
            cases=[CaseResult(id="1", input="a", outputs=[out], latency_ms=1, status="ok")],
        )

    calls = []

    def counting_embed(texts):
        calls.append(list(texts))
        return np.array([[float(len(t)), 1.0] for t in texts])

    path = tmp_path / "embeddings.npy"
    cache = EmbeddingCache(path)
    _compare(snap("aaaa"), snap("bb"), embed_fn=counting_embed, cache=cache)
    cache.save()
    assert len(calls) == 1

    cache2 = EmbeddingCache(path)
    _compare(snap("aaaa"), snap("bb"), embed_fn=counting_embed, cache=cache2)
    assert len(calls) == 1  # everything served from the persisted cache

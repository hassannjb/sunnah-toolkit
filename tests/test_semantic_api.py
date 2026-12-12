"""API query encoder: selection, scoring, and fail-soft fallback to local v2.

No model loads and no network: the artifact index is faked, and the embedding
client is monkeypatched at the `embedding_api.embed_texts` boundary.
"""

from __future__ import annotations

import httpx
import numpy as np
import pytest

from sunnah_toolkit.core import (
    embedding_api,
    retrieval,
    semantic,
    semantic_api,
    semantic_v2,
)

TAG = "test-api"


def _result(vec) -> embedding_api.EmbedResult:
    return embedding_api.EmbedResult(
        np.asarray([vec], dtype=np.float32), 3, 1
    )


def _index(prefix: str = "", ar: bool = True) -> semantic_api._Index:
    idx = semantic_api._Index()
    idx.tag = TAG
    idx.meta = {
        "provider": "voyage",
        "model_id": "voyage-3",
        "dim": 2,
        "query_prefix": prefix,
        "query_input_type": "query",
        "partial": False,
    }
    idx.en = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    idx.ar = (
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32) if ar else None
    )
    idx.content_mask = np.array([True, True])
    idx.collection_ids = np.array([0, 1], dtype=np.int32)
    idx.collection_index = {"bukhari": 0, "muslim": 1}
    semantic_api._INDEX[TAG] = idx
    semantic_api._QUERY_CACHE.clear()
    return idx


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("VOYAGE_API_KEY", "test-key")
    semantic_api._INDEX.pop(TAG, None)
    semantic_api._QUERY_CACHE.clear()
    yield
    semantic_api._INDEX.pop(TAG, None)
    semantic_api._QUERY_CACHE.clear()


def test_backend_selected_by_env(monkeypatch):
    monkeypatch.setenv("SEMANTIC_BACKEND", f"api:{TAG}")
    backend = retrieval.semantic_backend()
    assert isinstance(backend, semantic_api.Backend)
    assert backend.tag == TAG


def test_default_backend_unchanged(monkeypatch):
    monkeypatch.delenv("SEMANTIC_BACKEND", raising=False)
    assert retrieval.semantic_backend() is semantic


def test_v2_backend_still_selected(monkeypatch):
    monkeypatch.setenv("SEMANTIC_BACKEND", "v2")
    assert retrieval.semantic_backend() is semantic_v2


def test_query_uses_api_vector(monkeypatch):
    _index()
    seen = {}

    def fake(texts, **kwargs):
        seen["texts"] = texts
        seen.update(kwargs)
        return _result([0.0, 1.0])

    monkeypatch.setattr(embedding_api, "embed_texts", fake)
    hits = semantic_api.retrieve(TAG, "anything", limit=2)
    assert seen["texts"] == ["anything"]
    assert seen["provider"] == "voyage"
    assert seen["model"] == "voyage-3"
    assert seen["input_type"] == "query"
    assert [i for i, _ in hits] == [1, 0]


def test_query_prefix_from_meta(monkeypatch):
    _index(prefix="query: ")
    seen = {}
    monkeypatch.setattr(
        embedding_api, "embed_texts",
        lambda texts, **kw: seen.update(t=texts) or _result([1.0, 0.0]),
    )
    semantic_api.retrieve(TAG, "prayer")
    assert seen["t"] == ["query: prayer"]


def test_missing_key_falls_back(monkeypatch):
    _index()
    monkeypatch.delenv("VOYAGE_API_KEY")
    monkeypatch.setattr(
        embedding_api, "embed_texts",
        lambda *a, **k: pytest.fail("API must not be called without a key"),
    )
    called = {}

    def local(query, collection=None, limit=100, combine=None):
        called["query"] = query
        return [(0, 1.0)]

    monkeypatch.setattr(semantic_v2, "retrieve", local)
    assert semantic_api.retrieve(TAG, "mercy") == [(0, 1.0)]
    assert called["query"] == "mercy"


def test_api_error_falls_back(monkeypatch):
    _index()

    def boom(*args, **kwargs):
        raise embedding_api.EmbeddingError("HTTP 500")

    monkeypatch.setattr(embedding_api, "embed_texts", boom)
    monkeypatch.setattr(semantic_v2, "retrieve", lambda *a, **k: [(1, 0.5)])
    assert semantic_api.retrieve(TAG, "mercy") == [(1, 0.5)]


def test_timeout_falls_back(monkeypatch):
    _index()

    def slow(*args, **kwargs):
        raise httpx.TimeoutException("timed out")

    monkeypatch.setattr(embedding_api, "embed_texts", slow)
    monkeypatch.setattr(semantic_v2, "retrieve", lambda *a, **k: [(0, 0.9)])
    assert semantic_api.retrieve(TAG, "mercy") == [(0, 0.9)]


def test_dim_mismatch_falls_back(monkeypatch):
    _index()
    monkeypatch.setattr(
        embedding_api, "embed_texts",
        lambda *a, **k: _result([1.0, 0.0, 0.0]),
    )
    monkeypatch.setattr(semantic_v2, "retrieve", lambda *a, **k: [(1, 0.2)])
    assert semantic_api.retrieve(TAG, "mercy") == [(1, 0.2)]


def test_success_is_cached(monkeypatch):
    _index()
    calls = []

    def fake(texts, **kwargs):
        calls.append(texts)
        return _result([1.0, 0.0])

    monkeypatch.setattr(embedding_api, "embed_texts", fake)
    semantic_api.retrieve(TAG, "mercy")
    semantic_api.retrieve(TAG, "mercy")
    assert len(calls) == 1


def test_collection_filter(monkeypatch):
    _index()
    monkeypatch.setattr(
        embedding_api, "embed_texts", lambda *a, **k: _result([1.0, 0.0])
    )
    assert [
        i for i, _ in semantic_api.retrieve(TAG, "mercy", collection="muslim")
    ] == [1]
    assert semantic_api.retrieve(TAG, "mercy", collection="nope") == []


def test_search_resolves_hadiths(monkeypatch):
    from sunnah_toolkit.core.data import load

    _index()
    monkeypatch.setattr(
        embedding_api, "embed_texts", lambda *a, **k: _result([0.0, 1.0])
    )
    hits = semantic_api.search(TAG, "mercy", limit=1)
    assert len(hits) == 1
    assert hits[0][0] is load().bm25_corpus[1]
    assert hits[0][1] == pytest.approx(1.0)


def test_empty_query_short_circuits(monkeypatch):
    monkeypatch.setattr(
        embedding_api, "embed_texts",
        lambda *a, **k: pytest.fail("must not embed an empty query"),
    )
    assert semantic_api.retrieve(TAG, "   ") == []


def test_missing_artifacts_raise_file_not_found(monkeypatch):
    monkeypatch.delenv("SEMANTIC_BACKEND", raising=False)
    with pytest.raises(FileNotFoundError):
        semantic_api.retrieve("no-such-tag", "mercy")

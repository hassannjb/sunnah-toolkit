"""API-backed query encoder for the semantic leg, with local v2 fallback.

`SEMANTIC_BACKEND=api:<tag>` selects the artifact directory
`data/emb/<tag>` built by `scripts/build_embeddings_api.py`. Queries are
embedded by the hosted provider recorded in that tag's `meta.json`; corpus
vectors stay on the host, so no embedding model needs to be resident.

Fail-soft contract, the same as `core/llm_router.py`: any API problem
(missing key, timeout, HTTP error, malformed or wrong-dimension response)
logs and falls back to `semantic_v2` for that query. Search never fails
because the API is down, as long as the local v2 artifacts are present.

Config:
    SEMANTIC_BACKEND=api:<tag>   enable this backend (default off: v1)
    SEMANTIC_API_TIMEOUT        seconds per query call (default 2.0)
"""

from __future__ import annotations

import json
import logging
import os
from collections import OrderedDict
from threading import Lock

import numpy as np

from . import embedding_api, semantic_v2
from .data import Hadith, load

logger = logging.getLogger(__name__)

EMB_ROOT = semantic_v2.EMB_ROOT


def default_timeout() -> float:
    try:
        return float(os.environ.get("SEMANTIC_API_TIMEOUT", "2.0"))
    except ValueError:
        return 2.0


class _Index:
    def __init__(self) -> None:
        self.tag: str | None = None
        self.en: np.ndarray | None = None
        self.ar: np.ndarray | None = None
        self.meta: dict | None = None
        self.content_mask: np.ndarray | None = None
        self.collection_ids: np.ndarray | None = None
        self.collection_index: dict[str, int] = {}


_INDEX: dict[str, _Index] = {}
_lock = Lock()


def artifact_dir(tag: str):
    return EMB_ROOT / tag


def _ensure_loaded(tag: str) -> _Index:
    idx = _INDEX.get(tag)
    if idx is not None:
        return idx
    with _lock:
        idx = _INDEX.get(tag)
        if idx is not None:
            return idx

        d = artifact_dir(tag)
        meta_path = d / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"API embeddings not built for tag {tag!r}. Run: "
                f"python -m scripts.build_embeddings_api --provider <provider> "
                f"--tag {tag}"
            )
        meta = json.loads(meta_path.read_text())
        if meta.get("provider") not in embedding_api.PROVIDERS:
            raise RuntimeError(
                f"{meta_path} has no hosted provider "
                f"(provider={meta.get('provider')!r}); api:<tag> needs "
                f"artifacts from scripts/build_embeddings_api.py"
            )
        if meta.get("partial"):
            raise RuntimeError(
                f"{d} was built with --limit "
                f"(partial={meta.get('vector_count')} vectors) and is not "
                f"usable for retrieval. Rebuild without --limit."
            )

        library = load()
        corpus = library.bm25_corpus
        n = len(corpus)

        def _load(name: str) -> np.ndarray | None:
            p = d / f"{name}.npy"
            if not p.exists():
                return None
            arr = np.load(p).astype(np.float32)
            if arr.shape[0] != n:
                raise RuntimeError(
                    f"{p} has {arr.shape[0]} vectors but the corpus has {n}. "
                    f"Rebuild: python -m scripts.build_embeddings_api "
                    f"--provider {meta['provider']} --tag {tag}"
                )
            return arr

        en = _load("en")
        ar = _load("ar")
        if en is None and ar is None:
            raise FileNotFoundError(f"No en.npy or ar.npy under {d}")

        idx = _Index()
        idx.tag = tag
        idx.meta = meta
        idx.en = en
        idx.ar = ar
        idx.content_mask = np.array(
            [
                bool((h.english_narrator + h.english_text).strip())
                or bool(h.arabic.strip())
                for h in corpus
            ]
        )
        col_index: dict[str, int] = {}
        col_ids = np.empty(n, dtype=np.int32)
        for i, h in enumerate(corpus):
            cid = col_index.setdefault(h.collection, len(col_index))
            col_ids[i] = cid
        idx.collection_index = col_index
        idx.collection_ids = col_ids
        _INDEX[tag] = idx
        logger.info(
            "semantic_api loaded tag=%s provider=%s model=%s dim=%s en=%s ar=%s",
            tag, meta.get("provider"), meta.get("model_id"), meta.get("dim"),
            en is not None, ar is not None,
        )
        return idx


_QUERY_CACHE: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
_QUERY_CACHE_MAX = 256


def _encode_query(tag: str, idx: _Index, query: str) -> np.ndarray | None:
    key = (tag, query)
    cached = _QUERY_CACHE.get(key)
    if cached is not None:
        _QUERY_CACHE.move_to_end(key)
        return cached.copy()

    assert idx.meta is not None
    meta = idx.meta
    provider = meta["provider"]
    key_env = embedding_api.PROVIDERS[provider]["key_env"]
    if not embedding_api.api_key(provider):
        logger.warning(
            "semantic_api: %s not set; falling back to local v2", key_env
        )
        return None

    prefix = meta.get("query_prefix", "")
    try:
        result = embedding_api.embed_texts(
            [prefix + query],
            provider=provider,
            model=meta["model_id"],
            input_type=meta.get("query_input_type"),
            batch_size=1,
            timeout=default_timeout(),
            max_retries=0,
        )
    except Exception as e:
        logger.warning(
            "semantic_api: query embedding failed (%s: %s); "
            "falling back to local v2",
            type(e).__name__, e,
        )
        return None

    vec = result.vectors[0]
    dim = idx.en.shape[1] if idx.en is not None else idx.ar.shape[1]
    if vec.shape[0] != dim:
        logger.warning(
            "semantic_api: API returned dim %d, artifacts have %d; "
            "falling back to local v2",
            vec.shape[0], dim,
        )
        return None

    _QUERY_CACHE[key] = vec
    if len(_QUERY_CACHE) > _QUERY_CACHE_MAX:
        _QUERY_CACHE.popitem(last=False)
    return vec.copy()


def _scores(
    idx: _Index,
    q: np.ndarray,
    collection: str | None,
    combine: str,
) -> np.ndarray | None:
    en, ar = idx.en, idx.ar
    if combine == "en" or ar is None:
        scores = en @ q
    elif combine == "ar" or en is None:
        scores = ar @ q
    elif combine == "mean":
        scores = (en @ q + ar @ q) * 0.5
    else:  # "max"
        scores = np.maximum(en @ q, ar @ q)

    scores = np.where(idx.content_mask, scores, -np.inf)
    if collection is not None:
        cid = idx.collection_index.get(collection)
        if cid is None:
            return None
        scores = np.where(idx.collection_ids == cid, scores, -np.inf)
    return scores


def retrieve(
    tag: str,
    query: str,
    collection: str | None = None,
    limit: int = 100,
    combine: str | None = None,
) -> list[tuple[int, float]]:
    """Return (corpus_idx, score) top-N. Interface-compatible with semantic_v2."""
    if not query.strip():
        return []

    idx = _ensure_loaded(tag)
    q = _encode_query(tag, idx, query)
    if q is None:
        return semantic_v2.retrieve(
            query, collection=collection, limit=limit, combine=combine
        )

    combine = (combine or semantic_v2.default_combine()).lower()
    scores = _scores(idx, q, collection, combine)
    if scores is None:
        return []

    k = min(limit, scores.size)
    top_idx = np.argpartition(-scores, range(k))[:k]
    top_idx = top_idx[np.argsort(-scores[top_idx])]
    return [
        (int(i), float(scores[int(i)]))
        for i in top_idx
        if np.isfinite(scores[int(i)])
    ]


def search(
    tag: str, query: str, collection: str | None = None, limit: int = 10
) -> list[tuple[Hadith, float]]:
    corpus = load().bm25_corpus
    return [(corpus[i], s) for i, s in retrieve(tag, query, collection, limit)]


def info(tag: str | None = None) -> dict:
    if not tag:
        return {"available": False, "tag": None}
    p = artifact_dir(tag) / "meta.json"
    if not p.exists():
        return {"available": False, "tag": tag}
    meta = json.loads(p.read_text())
    return {
        "available": True,
        "tag": tag,
        "loaded": tag in _INDEX,
        "provider": meta.get("provider"),
        "model_id": meta.get("model_id"),
        "dim": meta.get("dim"),
        "vector_count": meta.get("vector_count"),
        "languages": meta.get("languages"),
        "built": meta.get("built"),
        "partial": meta.get("partial"),
    }


class Backend:
    """Module-shaped facade so retrieval can treat this like semantic_v2."""

    def __init__(self, tag: str) -> None:
        self.tag = tag

    def retrieve(
        self, query: str, collection: str | None = None, limit: int = 100
    ) -> list[tuple[int, float]]:
        return retrieve(self.tag, query, collection=collection, limit=limit)

    def search(
        self, query: str, collection: str | None = None, limit: int = 10
    ) -> list[tuple[Hadith, float]]:
        return search(self.tag, query, collection=collection, limit=limit)

    def info(self) -> dict:
        return info(self.tag)


_BACKENDS: dict[str, Backend] = {}


def backend(tag: str) -> Backend:
    return _BACKENDS.setdefault(tag, Backend(tag))

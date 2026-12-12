"""Union-of-three first-stage retrieval.

Runs BM25 keyword, bi-encoder semantic, and Arabic-skeleton term retrievers
in parallel, deduplicates by corpus index, and returns a list of Candidate
records. Each candidate carries the per-retriever raw score AND a [0,1]
min-max normalised score so the diagnostics in the UI / eval logs are
comparable across retrievers (the cross-encoder reranker, when wired in
Phase C, supersedes these as the final ordering signal).
"""

from __future__ import annotations

import atexit
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import chapters, semantic, semantic_api, semantic_v2
from .data import Hadith, load

logger = logging.getLogger(__name__)

# ME-005: module-level pool so we don't pay ~1-3 ms of thread-create
# overhead per query. Three workers — one per retriever (bm25, semantic,
# term). The retrievers release the GIL inside numpy/torch kernels so a
# tiny shared pool is sufficient.
_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="retrieval")
# Graceful shutdown on interpreter exit — avoids the "ThreadPoolExecutor
# is still running" RuntimeWarning during pytest teardown.
atexit.register(_POOL.shutdown, wait=False)


@dataclass
class Candidate:
    corpus_idx: int
    hadith: Hadith
    sources: set[str] = field(default_factory=set)
    bm25: float = 0.0
    semantic: float = 0.0
    term: float = 0.0
    bm25_norm: float = 0.0
    semantic_norm: float = 0.0
    term_norm: float = 0.0
    # Optional legs (v2 only, each behind an env switch): members of
    # chapters whose title matches the query, and near-duplicate narrations
    # of the top semantic hits.
    chapter: float = 0.0
    neighbor: float = 0.0
    chapter_norm: float = 0.0
    neighbor_norm: float = 0.0
    matched_words: set[str] = field(default_factory=set)


def _minmax(values: list[float]) -> list[float]:
    """Min-max normalise to [0, 1].

    LO-002: when every value is tied (hi == lo) we return 1.0 across the
    board so a tied-but-valid signal still contributes to the heuristic
    weighted sum. The prior `1.0 if v > 0 else 0.0` branch silently zeroed
    legitimate scores in edge cases where every retrieved score happened to
    be the same positive number.
    """
    if not values:
        return values
    lo = min(values)
    hi = max(values)
    if hi - lo < 1e-12:
        return [1.0] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


def default_k() -> int:
    """$RETRIEVER_K: candidates per retriever leg (default 100). Retrieval is
    the cheap stage; the reranker only sees the first-stage top N anyway."""
    try:
        return max(1, int(os.environ.get("RETRIEVER_K", "100")))
    except ValueError:
        return 100


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def neighbors_enabled() -> bool:
    return os.environ.get("RETRIEVAL_NEIGHBORS", "").strip() in ("1", "true", "yes")


def semantic_backend():
    """$SEMANTIC_BACKEND picks the bi-encoder leg: "v1" (MiniLM, default),
    "v2" (bge-m3, dual-language, chapter-aware; see core/semantic_v2.py), or
    "api:<tag>" (hosted query encoder over precomputed vectors, with local v2
    fallback; see core/semantic_api.py)."""
    value = os.environ.get("SEMANTIC_BACKEND", "v1").strip()
    lowered = value.lower()
    if lowered.startswith("api:"):
        return semantic_api.backend(value.split(":", 1)[1])
    if lowered == "v2":
        return semantic_v2
    return semantic


def retrieve_union(
    query: str,
    collection: str | None = None,
    k_per_retriever: int | None = None,
) -> list[Candidate]:
    """Returns deduplicated union of (bm25 ∪ semantic ∪ term) top-K each.

    Order of the returned list is NOT a final ranking — it's stable but
    arbitrary (insertion order of the merge). The cross-encoder reranker
    is responsible for producing the user-facing order.
    """
    if not query.strip():
        return []
    if k_per_retriever is None:
        k_per_retriever = default_k()

    library = load()
    corpus = library.bm25_corpus
    v2 = semantic_backend() is semantic_v2

    def _bm25():
        t0 = time.perf_counter()
        out = library.retrieve_keyword(query, collection=collection, limit=k_per_retriever)
        logger.debug("retrieve_union: bm25 %d hits in %.1f ms", len(out), (time.perf_counter() - t0) * 1000)
        return out

    def _sem():
        t0 = time.perf_counter()
        try:
            out = semantic_backend().retrieve(query, collection=collection, limit=k_per_retriever)
        except FileNotFoundError:
            logger.warning("retrieve_union: semantic embeddings unavailable; skipping")
            out = []
        logger.debug("retrieve_union: semantic %d hits in %.1f ms", len(out), (time.perf_counter() - t0) * 1000)
        return out

    def _term():
        t0 = time.perf_counter()
        out, _word_freq = library.retrieve_term(query, collection=collection, limit=k_per_retriever)
        logger.debug("retrieve_union: term %d hits in %.1f ms", len(out), (time.perf_counter() - t0) * 1000)
        return out

    t_total = time.perf_counter()
    # ME-005: use the module-level _POOL. The bi-encoder is the slow leg;
    # BM25 and term are CPU-cheap. ThreadPoolExecutor is fine here: the
    # bi-encoder releases the GIL inside torch ops, and BM25 / term spend
    # most time in numpy / dict ops which also release.
    f_bm25 = _POOL.submit(_bm25)
    f_sem = _POOL.submit(_sem)
    f_term = _POOL.submit(_term)
    bm25_hits = f_bm25.result()
    sem_hits = f_sem.result()
    term_hits = f_term.result()

    # The extra legs reuse the query vector the semantic leg just cached, so
    # they cost a matmul each rather than another bge-m3 forward pass.
    chapter_hits: list[tuple[int, float]] = []
    if v2 and chapters.enabled():
        try:
            chapter_hits = chapters.retrieve(query, collection=collection)
        except (FileNotFoundError, RuntimeError) as e:
            logger.warning("retrieve_union: chapter leg unavailable: %s", e)
    neighbor_hits: list[tuple[int, float]] = []
    if v2 and neighbors_enabled() and sem_hits:
        seeds = [idx for idx, _ in sem_hits[: _int_env("NEIGHBOR_SEEDS", 8)]]
        neighbor_hits = semantic_v2.neighbors(
            seeds,
            k=_int_env("NEIGHBOR_K", 5),
            min_sim=_float_env("NEIGHBOR_MIN_SIM", 0.85),
            collection=collection,
        )

    bm25_norms = dict(zip(
        [idx for idx, _ in bm25_hits],
        _minmax([s for _, s in bm25_hits]),
    ))
    sem_norms = dict(zip(
        [idx for idx, _ in sem_hits],
        _minmax([s for _, s in sem_hits]),
    ))
    term_norms = dict(zip(
        [idx for idx, _, _ in term_hits],
        _minmax([s for _, s, _ in term_hits]),
    ))
    chapter_norms = dict(zip(
        [idx for idx, _ in chapter_hits],
        _minmax([s for _, s in chapter_hits]),
    ))
    neighbor_norms = dict(zip(
        [idx for idx, _ in neighbor_hits],
        _minmax([s for _, s in neighbor_hits]),
    ))

    merged: dict[int, Candidate] = {}

    def _get(idx: int) -> Candidate:
        c = merged.get(idx)
        if c is None:
            c = Candidate(corpus_idx=idx, hadith=corpus[idx])
            merged[idx] = c
        return c

    for idx, score in bm25_hits:
        c = _get(idx)
        c.sources.add("bm25")
        c.bm25 = score
        c.bm25_norm = bm25_norms.get(idx, 0.0)
    for idx, score in sem_hits:
        c = _get(idx)
        c.sources.add("semantic")
        c.semantic = score
        c.semantic_norm = sem_norms.get(idx, 0.0)
    for idx, score, matched in term_hits:
        c = _get(idx)
        c.sources.add("term")
        c.term = score
        c.term_norm = term_norms.get(idx, 0.0)
        c.matched_words |= matched
    for idx, score in chapter_hits:
        c = _get(idx)
        c.sources.add("chapter")
        c.chapter = score
        c.chapter_norm = chapter_norms.get(idx, 0.0)
    for idx, score in neighbor_hits:
        c = _get(idx)
        c.sources.add("neighbor")
        c.neighbor = score
        c.neighbor_norm = neighbor_norms.get(idx, 0.0)

    total_ms = (time.perf_counter() - t_total) * 1000.0
    logger.debug(
        "retrieve_union: %d unique candidates in %.1f ms "
        "(bm25=%d sem=%d term=%d chapter=%d neighbor=%d)",
        len(merged), total_ms, len(bm25_hits), len(sem_hits), len(term_hits),
        len(chapter_hits), len(neighbor_hits),
    )
    return list(merged.values())


def retrieve_union_multi(
    variants: list[str],
    collection: str | None = None,
    k_per_retriever: int | None = None,
    rrf_k: int = 60,
) -> list[Candidate]:
    """Run `retrieve_union` per variant and merge with Reciprocal Rank Fusion.

    For each variant's candidate list (already an unranked union of three
    retrievers), we assign a rank starting at 1 in the order returned. The
    RRF score per (variant, corpus_idx) is `1 / (rrf_k + rank)`. Scores are
    summed across variants and the final list is sorted descending.

    The returned `Candidate` for each corpus_idx carries the union of the
    per-variant `sources` and `matched_words`, plus the maximum per-signal
    score and normalised score observed across variants. The downstream
    cross-encoder is the source of the final ordering signal — RRF here
    just builds the candidate pool for the reranker.

    `rrf_k=60` is the canonical TREC default; small enough that high-ranked
    items dominate, large enough that mid-ranked items still contribute.
    """
    if not variants:
        return []

    per_variant_lists: list[list[Candidate]] = []
    for v in variants:
        per_variant_lists.append(
            retrieve_union(v, collection=collection, k_per_retriever=k_per_retriever)
        )

    rrf_scores: dict[int, float] = {}
    merged: dict[int, Candidate] = {}

    for cands in per_variant_lists:
        for rank, cand in enumerate(cands, start=1):
            idx = cand.corpus_idx
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
            existing = merged.get(idx)
            if existing is None:
                merged[idx] = Candidate(
                    corpus_idx=idx,
                    hadith=cand.hadith,
                    sources=set(cand.sources),
                    bm25=cand.bm25,
                    semantic=cand.semantic,
                    term=cand.term,
                    bm25_norm=cand.bm25_norm,
                    semantic_norm=cand.semantic_norm,
                    term_norm=cand.term_norm,
                    chapter=cand.chapter,
                    neighbor=cand.neighbor,
                    chapter_norm=cand.chapter_norm,
                    neighbor_norm=cand.neighbor_norm,
                    matched_words=set(cand.matched_words),
                )
            else:
                existing.sources |= cand.sources
                existing.matched_words |= cand.matched_words
                # Per-variant retrieve_union already min-max-normalises within
                # that variant's hit list, so taking the max across variants
                # is the best per-signal aggregate available without re-running
                # the normaliser over the merged universe.
                existing.bm25 = max(existing.bm25, cand.bm25)
                existing.semantic = max(existing.semantic, cand.semantic)
                existing.term = max(existing.term, cand.term)
                existing.bm25_norm = max(existing.bm25_norm, cand.bm25_norm)
                existing.semantic_norm = max(existing.semantic_norm, cand.semantic_norm)
                existing.term_norm = max(existing.term_norm, cand.term_norm)
                existing.chapter = max(existing.chapter, cand.chapter)
                existing.neighbor = max(existing.neighbor, cand.neighbor)
                existing.chapter_norm = max(existing.chapter_norm, cand.chapter_norm)
                existing.neighbor_norm = max(existing.neighbor_norm, cand.neighbor_norm)

    ordered = sorted(
        merged.values(),
        key=lambda c: rrf_scores.get(c.corpus_idx, 0.0),
        reverse=True,
    )
    logger.debug(
        "retrieve_union_multi: %d variants -> %d unique candidates",
        len(variants), len(ordered),
    )
    return ordered

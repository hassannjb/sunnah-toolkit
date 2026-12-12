"""Hosted embedding providers for the semantic leg.

One client serves both the offline corpus build
(`scripts/build_embeddings_api.py`) and the runtime query encoder
(`core/semantic_api.py`), so request shapes cannot drift between them.

Provider config is a plain registry: endpoint, key env var, per-provider
batch cap and input-type values, and a pinned model list with dimension and
list price. Model names are pinned on purpose: a vendor silently upgrading a
model changes the vector space, so `meta.json` records exactly what was used
and a new model means a new artifact tag.

Keys come from the environment. On the production host
`deploy/macos/run-api.sh` sources `~/.config/sunnah-toolkit/env`; never commit
keys.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

import httpx
import numpy as np

logger = logging.getLogger(__name__)

# List prices are per million input tokens and drift over time: treat them as
# a planning estimate, and the provider invoice as the source of truth.
PROVIDERS: dict[str, dict] = {
    "voyage": {
        "url": "https://api.voyageai.com/v1/embeddings",
        "key_env": "VOYAGE_API_KEY",
        "max_batch": 128,
        "doc_input_type": "document",
        "query_input_type": "query",
        "models": {
            "voyage-3": {"dim": 1024, "usd_per_mtok": 0.06},
            "voyage-3-lite": {"dim": 512, "usd_per_mtok": 0.02},
            "voyage-multilingual-2": {"dim": 1024, "usd_per_mtok": 0.12},
        },
    },
    "cohere": {
        "url": "https://api.cohere.com/v2/embed",
        "key_env": "COHERE_API_KEY",
        "max_batch": 96,
        "doc_input_type": "search_document",
        "query_input_type": "search_query",
        "models": {
            "embed-multilingual-v3.0": {"dim": 1024, "usd_per_mtok": 0.10},
            "embed-multilingual-light-v3.0": {"dim": 384, "usd_per_mtok": 0.02},
        },
    },
    "openai": {
        "url": "https://api.openai.com/v1/embeddings",
        "key_env": "OPENAI_API_KEY",
        "max_batch": 512,
        "doc_input_type": None,
        "query_input_type": None,
        "models": {
            "text-embedding-3-small": {"dim": 1536, "usd_per_mtok": 0.02},
            "text-embedding-3-large": {"dim": 3072, "usd_per_mtok": 0.13},
        },
    },
}

DEFAULT_MODELS = {name: next(iter(cfg["models"])) for name, cfg in PROVIDERS.items()}

_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}
_MAX_SLEEP = 60.0


class EmbeddingError(RuntimeError):
    """The provider rejected the request or kept failing after retries."""


@dataclass
class EmbedResult:
    vectors: np.ndarray  # float32 [n, dim], L2-normalised
    tokens: int
    requests: int


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def resolve(provider: str, model: str | None = None) -> tuple[dict, str, dict]:
    """Return (provider config, pinned model name, model spec)."""
    cfg = PROVIDERS.get(provider)
    if cfg is None:
        raise EmbeddingError(
            f"unknown provider {provider!r}; choose from {sorted(PROVIDERS)}"
        )
    name = model or DEFAULT_MODELS[provider]
    spec = cfg["models"].get(name)
    if spec is None:
        raise EmbeddingError(
            f"unknown model {name!r} for {provider}; "
            f"choose from {sorted(cfg['models'])}"
        )
    return cfg, name, spec


def api_key(provider: str) -> str | None:
    cfg = PROVIDERS.get(provider) or {}
    env = cfg.get("key_env")
    if not env:
        return None
    return os.environ.get(env, "").strip() or None


def _payload(
    provider: str, model: str, texts: list[str], input_type: str | None
) -> dict:
    if provider == "cohere":
        body: dict = {"texts": texts, "model": model, "embedding_types": ["float"]}
        if input_type:
            body["input_type"] = input_type
        return body
    if provider == "voyage":
        body = {"input": texts, "model": model}
        if input_type:
            body["input_type"] = input_type
        return body
    return {"input": texts, "model": model}


def _parse(provider: str, payload: dict, expected: int) -> tuple[list, int]:
    if provider == "cohere":
        raw = payload.get("embeddings") or {}
        vecs = raw.get("float") if isinstance(raw, dict) else raw
        tokens = int(
            ((payload.get("meta") or {}).get("billed_units") or {}).get(
                "input_tokens"
            )
            or 0
        )
    else:
        data = payload.get("data") or []
        data = sorted(data, key=lambda d: d.get("index", 0))
        vecs = [d.get("embedding") for d in data]
        tokens = int((payload.get("usage") or {}).get("total_tokens") or 0)
    if not vecs or len(vecs) != expected:
        raise EmbeddingError(
            f"{provider}: expected {expected} embeddings, got "
            f"{0 if not vecs else len(vecs)}"
        )
    if any(v is None for v in vecs):
        raise EmbeddingError(f"{provider}: response had a missing embedding")
    if len({len(v) for v in vecs}) != 1:
        raise EmbeddingError(f"{provider}: response embeddings disagree on dim")
    return vecs, tokens


def _post(
    client: httpx.Client,
    url: str,
    headers: dict,
    body: dict,
    *,
    timeout: float,
    max_retries: int,
) -> dict:
    last: Exception | None = None
    for attempt in range(max_retries + 1):
        retry_after: float | None = None
        try:
            resp = client.post(url, json=body, headers=headers, timeout=timeout)
        except httpx.HTTPError as e:
            last = e
        else:
            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError as e:
                    raise EmbeddingError(
                        f"{url} returned a non-JSON body: {e}"
                    ) from e
            message = f"{url} -> HTTP {resp.status_code}: {resp.text[:300]}"
            if resp.status_code not in _RETRY_STATUS:
                raise EmbeddingError(message)
            last = EmbeddingError(message)
            try:
                retry_after = float(resp.headers.get("retry-after", ""))
            except ValueError:
                retry_after = None
        if attempt < max_retries:
            delay = (
                retry_after
                if retry_after is not None
                else min(2.0**attempt, _MAX_SLEEP)
            )
            logger.warning(
                "embedding request failed (%s); retry %d/%d in %.1fs",
                last, attempt + 1, max_retries, delay,
            )
            _sleep(delay)
    raise EmbeddingError(
        f"embedding request failed after {max_retries + 1} attempts: {last}"
    )


def embed_texts(
    texts: list[str],
    *,
    provider: str,
    model: str | None = None,
    input_type: str | None = None,
    batch_size: int | None = None,
    timeout: float = 60.0,
    max_retries: int = 5,
    client: httpx.Client | None = None,
) -> EmbedResult:
    """Embed `texts`, returning normalised float32 vectors and token usage.

    Empty documents are sent as a single space: some providers reject empty
    input, and an empty hadith side is still a valid row in the corpus matrix.
    `client` is injectable so tests can use an httpx.MockTransport.
    """
    cfg, model_name, _spec = resolve(provider, model)
    if not api_key(provider):
        raise EmbeddingError(f"{cfg['key_env']} is not set")
    if not texts:
        return EmbedResult(np.zeros((0, _spec["dim"]), dtype=np.float32), 0, 0)

    texts = [t if t.strip() else " " for t in texts]
    batch = batch_size or cfg["max_batch"]
    own_client = client is None
    client = client or httpx.Client()
    headers = {"Authorization": f"Bearer {api_key(provider)}"}
    vectors: list[list[float]] = []
    tokens = 0
    requests = 0
    try:
        for start in range(0, len(texts), batch):
            chunk = texts[start : start + batch]
            body = _payload(provider, model_name, chunk, input_type)
            payload = _post(
                client, cfg["url"], headers, body,
                timeout=timeout, max_retries=max_retries,
            )
            vecs, used = _parse(provider, payload, len(chunk))
            vectors.extend(vecs)
            tokens += used
            requests += 1
    finally:
        if own_client:
            client.close()

    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr = arr / np.maximum(norms, 1e-12)
    return EmbedResult(arr, tokens, requests)

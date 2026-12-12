# Hosted embedding APIs for the semantic leg (issue #10)

Evaluate Voyage, Cohere and OpenAI embeddings against bge-m3 (v2) for the
semantic leg of retrieval. The corpus is embedded once through the API and
only the vectors stay on the host; each query costs one API call.

## How it works

- `scripts/build_embeddings_api.py` embeds the corpus and writes the v2
  artifact layout (`data/emb/<tag>/{en,ar}.npy` + `meta.json`) with the
  provider, the pinned model name, dimension, token usage and estimated cost.
  Runs are batched, retried with backoff (honouring `Retry-After`) and
  checkpointed, so a rate-limited or interrupted run resumes.
- `SEMANTIC_BACKEND=api:<tag>` selects those artifacts at query time
  (`core/semantic_api.py`). The query is encoded by the provider recorded in
  `meta.json`; the corpus matrices are scored locally.
- On a missing key, timeout (`SEMANTIC_API_TIMEOUT`, default 2 s), HTTP error
  or malformed vector, the query falls back to local v2 (bge-m3), the same
  fail-soft contract as `core/llm_router.py`. Covered by
  `tests/test_semantic_api.py`.
- The backend is off by default (`SEMANTIC_BACKEND=v1`); production keeps
  `v2` until the eval says otherwise.

## Artifacts and configuration

```bash
# build (one-off, on a fast machine; ~45k hadiths x 2 languages)
export VOYAGE_API_KEY=...          # or COHERE_API_KEY / OPENAI_API_KEY
python -m scripts.build_embeddings_api --provider voyage --model voyage-3

# serve
export SEMANTIC_BACKEND=api:voyage-3
export SEMANTIC_API_TIMEOUT=2.0     # optional
```

Copy `data/emb/<tag>/{en,ar}.npy` and `meta.json` to the host. Local v2
artifacts must stay present for the fallback.

On the production host the keys live in `~/.config/sunnah-toolkit/env`
(chmod 600), sourced by `deploy/macos/run-api.sh`. They are never part of the
repo or the image.

Pinned models in `core/embedding_api.py`:

| Provider | Model | Dim | List price / Mtok |
|---|---|---|---|
| Voyage | voyage-3 | 1024 | $0.06 |
| Voyage | voyage-3-lite | 512 | $0.02 |
| Voyage | voyage-multilingual-2 | 1024 | $0.12 |
| Cohere | embed-multilingual-v3.0 | 1024 | $0.10 |
| Cohere | embed-multilingual-light-v3.0 | 384 | $0.02 |
| OpenAI | text-embedding-3-small | 1536 | $0.02 |
| OpenAI | text-embedding-3-large | 3072 | $0.13 |

Prices are list prices for planning; the provider invoice is the actual one.
A tag's `meta.json` records the exact model string and token counts, so a
vendor model update cannot silently change an existing artifact: a new model
means a new tag.

## Trade-offs

- **Availability:** every search depends on the API being reachable. The
  local v2 fallback keeps search working during an outage, at the cost of
  keeping bge-m3 artifacts (and, on a fallback, the model) around.
- **Privacy:** hadith text is public, user queries are not. Queries leave
  the host to the provider; document that in the privacy page before
  enabling this in production.
- **Quality:** hosted models often win multilingual retrieval benchmarks,
  but that has to be measured on hadith text, not assumed.
- **Host resources:** with the API healthy, the 2.3 GB bge-m3 model is not
  loaded for queries; only the corpus matrices (90 to 180 MB total) are
  resident. A fallback still pays the model load.
- **Cost:** corpus embedding is a one-off few-dollar run; queries are a
  fraction of a cent each.
- **Latency:** one API round trip replaces one local bge-m3 forward pass
  (about 0.5 s on the 2015 MBP). Measure it from the host's connection.

## Evaluation

Blocked on the expert grades of `docs/eval/expert-sheet-20260801.xlsx`:

```bash
python -m scripts.ingest_eval_sheet docs/eval/expert-sheet-20260801.xlsx
SEMANTIC_BACKEND=v2 python -m scripts.eval_search --reranker minilm-l6 --save
SEMANTIC_BACKEND=api:voyage-3 python -m scripts.eval_search --reranker minilm-l6 --save
# repeat for cohere / openai tags
```

Compare graded NDCG@10 and, especially, Recall@100 on expert-added refs
against the production config (`SEMANTIC_BACKEND=v2`,
`RERANKER_NAME=minilm-l6`, `RERANKER_TOP_N=40`).

## Status of the acceptance criteria

- [x] Provider-agnostic build script with batching, retries, resumability.
- [x] `api:<tag>` query backend with timeout and local v2 fallback.
- [x] Fallback verified by test for API error, timeout and missing key.
- [ ] Eval numbers per provider vs bge-m3: pending expert grades and API keys.
- [ ] Measured per-query latency from the MBP and actual corpus cost: pending
      a host run; the build script records token usage and list-price cost in
      `meta.json`.
- [ ] Final recommendation: provisional below.

## Provisional recommendation

Keep `SEMANTIC_BACKEND=v2` as the production default. The API backend is
worth adopting only if the graded eval shows a clear NDCG@10 gain and an
expert-added Recall@100 gain large enough to justify the availability
dependency, the query privacy change and per-query cost. If the gain is
marginal, keep local bge-m3: it is slower per query but has no network
dependency. If the gain is real, run with a short timeout and keep the v2
fallback.

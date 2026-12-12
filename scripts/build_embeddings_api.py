"""Build v2-layout embeddings from a hosted embedding API.

Writes the same artifacts as `scripts/build_embeddings_v2.py`:

    data/emb/<tag>/en.npy   float16 [N, dim]
    data/emb/<tag>/ar.npy   float16 [N, dim]
    data/emb/<tag>/meta.json

so `core/semantic_api.py` can serve queries from them and the eval harness
can compare them with bge-m3 head to head. The corpus is embedded once,
offline; only the vectors travel to the production host.

Batching, retries and checkpointing live here: an interrupted run resumes
from the last checkpoint, and rate limits are retried with backoff (honouring
`Retry-After`) instead of killing a multi-thousand-request run. Token usage is
accumulated from the provider responses and priced at the registry's list
price in `meta.json`.

Keys are read from the environment:
    VOYAGE_API_KEY / COHERE_API_KEY / OPENAI_API_KEY
On the production host they live in ~/.config/sunnah-toolkit/env, sourced by
deploy/macos/run-api.sh. Never commit them.

Usage:
    python -m scripts.build_embeddings_api --provider voyage
    python -m scripts.build_embeddings_api --provider cohere --limit 200
    python -m scripts.build_embeddings_api --provider openai --lang en
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.build_embeddings_v2 import doc_ar, doc_en, fingerprint
from sunnah_toolkit.core import embedding_api
from sunnah_toolkit.core.data import load

ROOT = Path(__file__).resolve().parent.parent
EMB_ROOT = ROOT / "data" / "emb"

CHECKPOINT_EVERY = 2000


def _encode_resumable(
    texts: list[str],
    out_path: Path,
    *,
    provider: str,
    model: str,
    input_type: str | None,
    batch_size: int,
    timeout: float,
    max_retries: int,
    label: str,
    client=None,
) -> dict:
    """Embed `texts` into a float16 memmap, checkpointing after every chunk."""
    n = len(texts)
    _cfg, _model, spec = embedding_api.resolve(provider, model)
    progress_path = out_path.with_suffix(".progress")
    tokens = 0
    requests = 0

    if out_path.exists() and progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if int(progress.get("total", n)) != n:
            raise SystemExit(
                f"{progress_path} was written for {progress['total']} texts but "
                f"this corpus has {n}; delete it (and {out_path}) to rebuild"
            )
        done = int(progress.get("done", 0))
        tokens = int(progress.get("tokens", 0))
        requests = int(progress.get("requests", 0))
        if done >= n:
            print(f"  [{label}] already complete ({n:,} vectors) - skipping")
            return {"done": n, "tokens": tokens, "requests": requests}
        arr = np.lib.format.open_memmap(out_path, mode="r+")
        if arr.shape != (n, spec["dim"]):
            raise SystemExit(
                f"{out_path} has shape {arr.shape}, expected {(n, spec['dim'])}; "
                f"delete it to rebuild"
            )
        print(f"  [{label}] resuming at {done:,}/{n:,}")
    else:
        arr = np.lib.format.open_memmap(
            out_path, mode="w+", dtype=np.float16, shape=(n, spec["dim"])
        )
        done = 0

    start_done = done
    t0 = time.perf_counter()
    while done < n:
        chunk = texts[done : done + CHECKPOINT_EVERY]
        result = embedding_api.embed_texts(
            chunk,
            provider=provider,
            model=model,
            input_type=input_type,
            batch_size=batch_size or None,
            timeout=timeout,
            max_retries=max_retries,
            client=client,
        )
        if result.vectors.shape[1] != spec["dim"]:
            raise SystemExit(
                f"  [{label}] {provider}/{model} returned dim "
                f"{result.vectors.shape[1]}, registry says {spec['dim']}"
            )
        arr[done : done + len(chunk)] = result.vectors.astype(np.float16)
        arr.flush()
        done += len(chunk)
        tokens += result.tokens
        requests += result.requests
        progress_path.write_text(json.dumps({
            "done": done, "total": n,
            "tokens": tokens, "requests": requests,
        }))

        elapsed = time.perf_counter() - t0
        rate = (done - start_done) / elapsed if elapsed else 0
        print(
            f"  [{label}] {done:,}/{n:,}  {rate:.1f} doc/s  "
            f"tokens so far {tokens:,}  requests {requests:,}  "
            f"elapsed {elapsed/60:.1f}m",
            flush=True,
        )

    progress_path.unlink(missing_ok=True)
    return {"done": n, "tokens": tokens, "requests": requests}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--provider", required=True,
                    choices=sorted(embedding_api.PROVIDERS))
    ap.add_argument("--model", default="",
                    help="Pinned model name (default: provider's first entry).")
    ap.add_argument("--tag", default="", help="Output dir under data/emb.")
    ap.add_argument("--lang", default="both", choices=["en", "ar", "both"])
    ap.add_argument("--batch-size", type=int, default=0,
                    help="Texts per API request (0 = provider max).")
    ap.add_argument("--limit", type=int, default=0,
                    help="Only embed the first N hadiths (smoke test).")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--max-retries", type=int, default=5)
    args = ap.parse_args()

    cfg, model_name, spec = embedding_api.resolve(
        args.provider, args.model or None
    )
    if not embedding_api.api_key(args.provider):
        ap.error(f"{cfg['key_env']} is not set")
    tag = args.tag or model_name
    out_dir = EMB_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading hadith library ...")
    library = load()
    corpus = library.bm25_corpus
    if args.limit:
        corpus = corpus[: args.limit]
    print(f"  {len(corpus):,} hadiths")

    texts_en = [doc_en(h) for h in corpus]
    texts_ar = [doc_ar(h) for h in corpus]
    n_empty_en = sum(1 for t in texts_en if not t.strip())
    n_empty_ar = sum(1 for t in texts_ar if not t.strip())
    print(f"  empty docs: en={n_empty_en} ar={n_empty_ar}")

    langs = ["en", "ar"] if args.lang == "both" else [args.lang]
    t0 = time.perf_counter()
    usage: dict[str, dict] = {}
    for lang in langs:
        texts = texts_en if lang == "en" else texts_ar
        print(f"\nEmbedding {lang} ({len(texts):,} docs, "
              f"batch={args.batch_size or cfg['max_batch']}) ...")
        usage[lang] = _encode_resumable(
            texts,
            out_dir / f"{lang}.npy",
            provider=args.provider,
            model=model_name,
            input_type=cfg["doc_input_type"],
            batch_size=args.batch_size,
            timeout=args.timeout,
            max_retries=args.max_retries,
            label=lang,
        )

    tokens_total = sum(u["tokens"] for u in usage.values())
    cost = tokens_total * spec["usd_per_mtok"] / 1_000_000
    meta = {
        "tag": tag,
        "backend": f"api:{tag}",
        "provider": args.provider,
        "model_id": model_name,
        "model_version": model_name,
        "dim": spec["dim"],
        "vector_count": len(corpus),
        "normalized": True,
        "dtype": "float16",
        "doc_prefix": "",
        "query_prefix": "",
        "doc_input_type": cfg["doc_input_type"],
        "query_input_type": cfg["query_input_type"],
        "languages": langs,
        "template_en": "english_bab_name + '. ' + english_text  (narrator excluded)",
        "template_ar": "arabic_bab_name + '. ' + strip_narrator_markup(arabic)",
        "fingerprint_en": fingerprint(texts_en),
        "fingerprint_ar": fingerprint(texts_ar),
        "tokens": {lang: u["tokens"] for lang, u in usage.items()},
        "requests": {lang: u["requests"] for lang, u in usage.items()},
        "tokens_total": tokens_total,
        "list_price_usd_per_mtok": spec["usd_per_mtok"],
        "estimated_cost_usd": round(cost, 4),
        "built": time.strftime("%Y-%m-%d %H:%M"),
        "build_seconds": round(time.perf_counter() - t0, 1),
        "partial": bool(args.limit),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\nDone in {(time.perf_counter() - t0)/60:.1f} min")
    print(f"  tokens: {tokens_total:,}  estimated corpus cost: ${cost:.4f} "
          f"(list price)")
    for lang in langs:
        p = out_dir / f"{lang}.npy"
        print(f"  {p}  ({p.stat().st_size // (1024*1024)} MB)")
    print(f"  {out_dir / 'meta.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""build_embeddings_api: checkpoint/resume and dimension guards (no network)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from scripts import build_embeddings_api as build
from sunnah_toolkit.core import embedding_api


@pytest.fixture(autouse=True)
def _tiny_dim(monkeypatch):
    real = embedding_api.resolve

    def fake(provider, model=None):
        cfg, name, spec = real(provider, model)
        return cfg, name, {**spec, "dim": 2}

    monkeypatch.setattr(embedding_api, "resolve", fake)


def _memmap(path, rows, dim=2, fill=0):
    arr = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float16, shape=(rows, dim)
    )
    arr[:] = fill
    arr.flush()
    del arr


def _run(texts, out, **overrides):
    kwargs = dict(
        provider="voyage",
        model="voyage-3",
        input_type="document",
        batch_size=0,
        timeout=5,
        max_retries=0,
        label="en",
    )
    kwargs.update(overrides)
    return build._encode_resumable(texts, out, **kwargs)


def test_already_complete_skips_api(tmp_path, monkeypatch):
    out = tmp_path / "en.npy"
    _memmap(out, 4, fill=1)
    out.with_suffix(".progress").write_text(
        json.dumps({"done": 4, "total": 4, "tokens": 12, "requests": 2})
    )

    def fail(*args, **kwargs):
        raise AssertionError("complete artifact must not call the API")

    monkeypatch.setattr(embedding_api, "embed_texts", fail)
    assert _run(["a", "b", "c", "d"], out) == {
        "done": 4, "tokens": 12, "requests": 2,
    }


def test_resume_continues_from_progress(tmp_path, monkeypatch):
    out = tmp_path / "en.npy"
    _memmap(out, 3)
    out.with_suffix(".progress").write_text(
        json.dumps({"done": 2, "total": 3, "tokens": 5, "requests": 1})
    )
    calls = []

    def fake(texts, **kwargs):
        calls.append(texts)
        return embedding_api.EmbedResult(
            np.ones((len(texts), 2), dtype=np.float32), 4, 1
        )

    monkeypatch.setattr(embedding_api, "embed_texts", fake)
    stats = _run(["a", "b", "c"], out)
    assert calls == [["c"]]
    assert stats == {"done": 3, "tokens": 9, "requests": 2}
    arr = np.load(out)
    assert arr[2].tolist() == [1.0, 1.0]
    assert not out.with_suffix(".progress").exists()


def test_progress_total_mismatch_refuses(tmp_path):
    out = tmp_path / "en.npy"
    _memmap(out, 4)
    out.with_suffix(".progress").write_text(
        json.dumps({"done": 2, "total": 4})
    )
    with pytest.raises(SystemExit):
        _run(["a", "b"], out)


def test_dim_mismatch_refuses(tmp_path, monkeypatch):
    out = tmp_path / "en.npy"
    _memmap(out, 2, dim=2)
    monkeypatch.setattr(
        embedding_api, "embed_texts",
        lambda texts, **kw: embedding_api.EmbedResult(
            np.ones((len(texts), 3), dtype=np.float32), 1, 1
        ),
    )
    with pytest.raises(SystemExit):
        _run(["a", "b"], out)

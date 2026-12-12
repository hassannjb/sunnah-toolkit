"""Hosted embedding client: request shapes, parsing, retries, batching."""

from __future__ import annotations

import json

import httpx
import pytest

from sunnah_toolkit.core import embedding_api


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("VOYAGE_API_KEY", "k")
    monkeypatch.setenv("COHERE_API_KEY", "k")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setattr(embedding_api, "_sleep", lambda seconds: None)


def test_voyage_request_and_normalised_output():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"] = str(req.url)
        seen["auth"] = req.headers["authorization"]
        seen["body"] = json.loads(req.content)
        return httpx.Response(
            200,
            json={"data": [{"embedding": [3.0, 4.0]}], "usage": {"total_tokens": 7}},
        )

    res = embedding_api.embed_texts(
        ["hello"], provider="voyage", model="voyage-3",
        input_type="document", client=_client(handler),
    )
    assert seen["url"] == "https://api.voyageai.com/v1/embeddings"
    assert seen["auth"] == "Bearer k"
    assert seen["body"] == {
        "input": ["hello"], "model": "voyage-3", "input_type": "document",
    }
    assert res.tokens == 7
    assert res.requests == 1
    assert res.vectors[0] == pytest.approx([0.6, 0.8])


def test_cohere_v2_shape():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(req.content)
        return httpx.Response(
            200,
            json={
                "embeddings": {"float": [[1.0, 0.0]]},
                "meta": {"billed_units": {"input_tokens": 5}},
            },
        )

    res = embedding_api.embed_texts(
        ["hello"], provider="cohere", input_type="search_query",
        client=_client(handler),
    )
    assert seen["body"]["texts"] == ["hello"]
    assert seen["body"]["input_type"] == "search_query"
    assert seen["body"]["embedding_types"] == ["float"]
    assert res.tokens == 5


def test_openai_shape():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(req.content)
        return httpx.Response(
            200,
            json={
                "data": [{"embedding": [1.0, 0.0], "index": 0}],
                "usage": {"total_tokens": 2},
            },
        )

    embedding_api.embed_texts(["a"], provider="openai", client=_client(handler))
    assert seen["body"] == {"input": ["a"], "model": "text-embedding-3-small"}


def test_retries_on_429_then_succeeds():
    responses = [
        httpx.Response(429, headers={"retry-after": "0"}),
        httpx.Response(
            200, json={"data": [{"embedding": [1.0]}], "usage": {"total_tokens": 1}}
        ),
    ]
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(1)
        return responses[len(calls) - 1]

    res = embedding_api.embed_texts(
        ["x"], provider="voyage", client=_client(handler)
    )
    assert len(calls) == 2
    assert res.requests == 1


def test_does_not_retry_400():
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(400, json={"error": "bad"})

    with pytest.raises(embedding_api.EmbeddingError):
        embedding_api.embed_texts(
            ["x"], provider="voyage", client=_client(handler)
        )
    assert len(calls) == 1


def test_gives_up_after_max_retries():
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(503)

    with pytest.raises(embedding_api.EmbeddingError):
        embedding_api.embed_texts(
            ["x"], provider="voyage", max_retries=2, client=_client(handler)
        )
    assert len(calls) == 3


def test_retries_timeout():
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ReadTimeout("slow", request=req)

    with pytest.raises(embedding_api.EmbeddingError):
        embedding_api.embed_texts(
            ["x"], provider="voyage", max_retries=1, client=_client(handler)
        )
    assert len(calls) == 2


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("VOYAGE_API_KEY")
    with pytest.raises(embedding_api.EmbeddingError):
        embedding_api.embed_texts(
            ["x"], provider="voyage",
            client=_client(lambda req: httpx.Response(500)),
        )


def test_batches_by_requested_size():
    sizes = []

    def handler(req: httpx.Request) -> httpx.Response:
        n = len(json.loads(req.content)["input"])
        sizes.append(n)
        return httpx.Response(
            200,
            json={
                "data": [{"embedding": [1.0]} for _ in range(n)],
                "usage": {"total_tokens": n},
            },
        )

    res = embedding_api.embed_texts(
        [f"t{i}" for i in range(5)], provider="voyage", batch_size=2,
        client=_client(handler),
    )
    assert sizes == [2, 2, 1]
    assert res.tokens == 5


def test_empty_texts_short_circuit():
    def handler(req: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    res = embedding_api.embed_texts([], provider="voyage", client=_client(handler))
    assert res.vectors.shape == (0, 1024)
    assert res.tokens == 0


def test_unknown_provider_or_model():
    with pytest.raises(embedding_api.EmbeddingError):
        embedding_api.resolve("nope")
    with pytest.raises(embedding_api.EmbeddingError):
        embedding_api.resolve("voyage", "no-such-model")

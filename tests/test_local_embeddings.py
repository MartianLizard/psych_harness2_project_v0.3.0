import json

import pytest

from psychbench.local_embeddings import LocalEmbeddingConfig, LocalOpenAIEmbeddingAdapter
from psychbench.local_model import InvalidResponseError


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def test_local_embeddings_are_loopback_only_and_require_identity():
    with pytest.raises(PermissionError):
        LocalEmbeddingConfig("https://example.com", "embed-model", "rev-1")
    config = LocalEmbeddingConfig("http://127.0.0.1:8080", "embed-model", "rev-1")
    adapter = LocalOpenAIEmbeddingAdapter(config)
    with pytest.raises(ValueError, match="identity"):
        adapter.embed(["text"], "other-model", "rev-1")


def test_openai_compatible_vectors_are_ordered_and_cached(tmp_path, monkeypatch):
    requests = []

    class FakeOpener:
        def open(self, request, timeout):
            payload = json.loads(request.data)
            requests.append((request.full_url, timeout, payload))
            vectors = {"alpha": [1.0, 0.0], "beta": [0.0, 1.0]}
            data = [
                {"index": index, "embedding": vectors[text]}
                for index, text in reversed(list(enumerate(payload["input"])))
            ]
            return _Response({"data": data})

    monkeypatch.setattr("psychbench.local_model._LOOPBACK_OPENER", FakeOpener())
    cache_path = tmp_path / "cache.sqlite"
    config = LocalEmbeddingConfig(
        "http://127.0.0.1:8080", "embed-model", "revision-7", cache_path=cache_path, batch_size=8,
    )
    adapter = LocalOpenAIEmbeddingAdapter(config)
    first = adapter.embed(["alpha", "beta"], "embed-model", "revision-7")
    second = adapter.embed(["beta", "alpha"], "embed-model", "revision-7")

    assert first == [[1.0, 0.0], [0.0, 1.0]]
    assert second == [[0.0, 1.0], [1.0, 0.0]]
    assert len(requests) == 1
    assert requests[0][0] == "http://127.0.0.1:8080/v1/embeddings"
    assert requests[0][2]["model"] == "embed-model"


def test_claim_cli_can_select_explicit_local_embedding_identity(tmp_path, monkeypatch, capsys):
    from psychbench.cli import main

    predicted_path = tmp_path / "predicted.json"
    reference_path = tmp_path / "reference.json"
    report_path = tmp_path / "report.json"
    claim = {"claim": "The speaker feels worried.", "category": "expressed_affect"}
    predicted_path.write_text(json.dumps([claim]), encoding="utf-8")
    reference_path.write_text(json.dumps([claim]), encoding="utf-8")

    class FakeAdapter:
        def __init__(self, config):
            self.config = config

        def embed(self, texts, model_id, model_revision="local"):
            assert model_id == "selected-local-embedder"
            assert model_revision == "commit-abc123"
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr("psychbench.local_embeddings.LocalOpenAIEmbeddingAdapter", FakeAdapter)
    monkeypatch.setattr("sys.argv", [
        "psychbench", "claim-evaluate", str(predicted_path), "--reference", str(reference_path),
        "--embedding-endpoint", "http://127.0.0.1:8080", "--embedding-model-id", "selected-local-embedder",
        "--embedding-model-revision", "commit-abc123", "--embedding-cache", str(tmp_path / "embeddings.sqlite"),
        "--out", str(report_path),
    ])
    main()
    capsys.readouterr()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["provenance"]["embedding_backend"] == "loopback_openai_compatible"
    assert report["provenance"]["embedding_model"] == "selected-local-embedder"
    assert report["provenance"]["embedding_revision"] == "commit-abc123"


def test_openai_embedding_response_shape_is_checked(monkeypatch):
    class FakeOpener:
        def open(self, request, timeout):
            return _Response({"data": [{"index": 0, "embedding": [0.1]}, {"index": 0, "embedding": [0.2]}]})

    monkeypatch.setattr("psychbench.local_model._LOOPBACK_OPENER", FakeOpener())
    adapter = LocalOpenAIEmbeddingAdapter(LocalEmbeddingConfig("http://localhost:8080", "embed-model", "rev-1"))
    with pytest.raises(InvalidResponseError, match="index"):
        adapter.embed(["one", "two"], "embed-model", "rev-1")

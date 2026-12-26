import json
import sqlite3

import pytest

from psychbench.decision_pipeline import load_question_set
from psychbench.label_retrieval import rank_labels, retrieval_metrics, retrieve_labels, text_units
from psychbench.local_model import ConnectionFailureError, InvalidResponseError, ModelUnavailableError, TimeoutFailureError
from psychbench.ollama_client import RemoteModelError
from psychbench.ollama_embeddings import IncompatibleEmbeddingsError, OllamaEmbeddingAdapter, OllamaEmbeddingConfig, similarity_matrix
from test_decision_pipeline import make_task
from test_ollama_decisions import FakeOllama

QUESTIONS = load_question_set()
WORDS = ["empty", "worry", "fair", "calm", "angry"]
SETTINGS = {"top_k": 3, "minimum_similarity": 0.2, "include_related": False}


def _vector(text):
    """Word counts plus a small constant, so similar words give similar vectors."""
    return [float(text.lower().count(word)) for word in WORDS] + [0.1]


@pytest.fixture
def server():
    fake = FakeOllama()
    fake.models = [{"name": "emb:latest", "model": "emb:latest", "digest": "d1", "capabilities": ["embedding"]}]
    fake.respond = lambda body: {"model": body["model"], "embeddings": [_vector(text) for text in body["input"]]}
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def _adapter(server, **options):
    return OllamaEmbeddingAdapter(OllamaEmbeddingConfig(**{"model": "emb", "endpoint": server.url, "timeout_seconds": 5, **options}))


def test_batches_prefixes_and_no_silent_truncation(server):
    adapter = _adapter(server, batch_size=2, query_prefix="Q: ", document_prefix="D: ")
    result = adapter.embed(["empty", "worry", "fair", "empty"], "query")
    bodies = [body for _, body in server.posts]
    assert [body["input"] for body in bodies] == [["Q: empty", "Q: worry"], ["Q: fair"]]
    assert all(body["truncate"] is False and "dimensions" not in body for body in bodies)
    assert result.vectors[0] == result.vectors[3] and len(result.vectors) == 4
    assert sum(value ** 2 for value in result.vectors[0]) == pytest.approx(1)
    adapter.embed(["empty"], "document")
    assert server.posts[-1][1]["input"] == ["D: empty"]


def test_cache_is_reused_only_for_the_same_model_and_settings(server, tmp_path):
    cache = tmp_path / "cache.sqlite"
    first = _adapter(server, cache_path=cache).embed(["empty secret"], "document")
    again = _adapter(server, cache_path=cache)
    assert again.embed(["empty secret"], "document") == first and again.cache_hits == 1 and again.requests == 0
    assert _adapter(server, cache_path=cache, document_prefix="x ").embed(["empty secret"], "document").space_id != first.space_id
    server.models[0]["digest"] = "d2"
    updated = _adapter(server, cache_path=cache)
    changed = updated.embed(["empty secret"], "document")
    assert updated.requests == 1 and changed.space_id != first.space_id
    with sqlite3.connect(cache) as db:
        assert "secret" not in json.dumps(db.execute("SELECT * FROM ollama_embedding_cache").fetchall())


def test_different_spaces_are_never_compared(server):
    left = _adapter(server).embed(["empty"], "query")
    server.models[0]["digest"] = "d2"
    with pytest.raises(IncompatibleEmbeddingsError):
        similarity_matrix(left, _adapter(server).embed(["empty"], "document"))


def test_dimensions_are_requested_and_checked(server):
    assert _adapter(server, dimensions=6).embed(["empty"], "query") and server.posts[0][1]["dimensions"] == 6
    with pytest.raises(InvalidResponseError, match="dimensions"):
        _adapter(server, dimensions=4).embed(["empty"], "query")


@pytest.mark.parametrize("response", [
    {"model": "emb", "embeddings": []}, {"model": "emb", "embeddings": [[0.0, 0.0]]}, {"model": "emb", "embeddings": [["a"]]},
    {"model": "emb", "embeddings": [[True]]}, {"model": "other", "embeddings": [[1.0]]}, {"model": "emb"}, [],
    b'{"model": "emb", "embeddings": [[NaN]]}',
])
def test_malformed_embeddings_are_refused(server, response):
    server.respond = lambda body: response
    with pytest.raises(InvalidResponseError):
        _adapter(server).embed(["empty"], "query")


def test_retries_are_bounded(server):
    good, calls = server.respond, []

    def flaky(body):
        calls.append(1)
        return (500, {}) if len(calls) == 1 else good(body)

    server.respond = flaky
    assert _adapter(server, retries=1).embed(["empty"], "query") and len(calls) == 2
    server.respond = lambda body: (500, {})
    server.posts.clear()
    with pytest.raises(ConnectionFailureError):
        _adapter(server, retries=2).embed(["empty"], "query")
    assert len(server.posts) == 3


def test_remote_missing_and_wrong_models_get_no_text(server):
    for change, error in (({"remote_host": "https://x"}, RemoteModelError), ({"capabilities": ["decision"]}, ModelUnavailableError), ({"name": "z", "model": "z"}, ModelUnavailableError)):
        original = dict(server.models[0])
        server.models[0].update(change)
        with pytest.raises(error):
            _adapter(server).embed(["empty"], "query")
        server.models[0] = original
    assert server.posts == []
    with pytest.raises(PermissionError):
        OllamaEmbeddingConfig(model="emb", endpoint="http://example.com")


def test_text_is_compared_as_a_whole_by_sentence_and_by_clause():
    units = text_units("I like tea, but the house feels empty. Bye.")
    assert units == ["I like tea, but the house feels empty. Bye.", "I like tea, but the house feels empty.", "I like tea", "but the house feels empty.", "Bye."]


def test_retrieval_picks_similar_labels_and_reports_the_rest(server):
    task = make_task("Work was fine. The house feels empty.")
    selected, info = retrieve_labels(task, QUESTIONS, _adapter(server), **SETTINGS)
    assert "expressed_affect.sad" in {label.label_id for label in selected} and len(selected) == 3
    assert len(info["scores"]) == 13 and len(info["not_screened"]) == 10 and info["model"]["digest"] == "d1"
    assert info["seconds"] > 0 and info["embedding_requests"] == len(server.posts)
    selected, info = retrieve_labels(task, QUESTIONS, _adapter(server), **{**SETTINGS, "top_k": 1, "include_related": True})
    assert info["reasons"]["concern_themes.rejection"] == "related_to:expressed_affect.sad"


@pytest.mark.parametrize("case", ["off", "few", "weak", "down", "timeout"])
def test_every_label_is_asked_when_retrieval_cannot_help(server, case, monkeypatch):
    options, adapter = dict(SETTINGS), _adapter(server, retries=0)
    if case == "off":
        adapter = None
    elif case == "few":
        options["top_k"] = 13
    elif case == "weak":
        monkeypatch.setattr("psychbench.label_retrieval.rank_labels", lambda *a: [(label.label_id, 0.1) for label in QUESTIONS.labels])
    elif case == "down":
        server.respond = lambda body: (500, {})
    else:
        def slow(*args):
            raise TimeoutFailureError("slow")
        monkeypatch.setattr("psychbench.label_retrieval.rank_labels", slow)
    selected, info = retrieve_labels(make_task(), QUESTIONS, adapter, **options)
    assert len(selected) == 13 and info["not_screened"] == [] and info["fallback"]


def test_negative_examples_are_not_used_as_label_documents(server):
    rank_labels(make_task(), QUESTIONS, _adapter(server))
    sent = {text for _, body in server.posts for text in body["input"]}
    assert not sent & {text for label in QUESTIONS.labels for text in label.negative_examples}


def test_ranking_metrics_match_a_hand_worked_example():
    # Text 1: label at rank 2. Text 2: labels at ranks 1 and 3. Text 3 has no label and does not count.
    report = retrieval_metrics([["a", "b", "c"]] * 3, [frozenset("b"), frozenset("ac"), frozenset()], ks=(1, 2, 3))
    assert report["texts_with_labels"] == 2
    assert report["recall_at"] == {"1": 0.25, "2": 0.75, "3": 1.0}
    assert report["mrr"] == pytest.approx((1 / 2 + 1) / 2)
    assert report["ndcg"] == pytest.approx((0.63093 + 1.5 / 1.63093) / 2, abs=1e-4)
    assert report["per_label"]["c"] == {"count": 1, "recall_at": {"1": 0.0, "2": 0.0, "3": 1.0}}

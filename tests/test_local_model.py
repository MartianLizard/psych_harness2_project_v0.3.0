import json

import pytest

from psychbench.local_model import (
    ConnectionFailureError,
    IncompleteGenerationError,
    InvalidJSONError,
    LlamaCppAdapter,
    LocalModelConfig,
    SchemaValidationError,
)


def _schema():
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "required": ["claims", "abstained"],
        "properties": {"claims": {"type": "array"}, "abstained": {"type": "boolean"}},
        "additionalProperties": False,
    }


def test_loopback_config_hash_and_generation_parameters():
    config = LocalModelConfig(
        provider="llamacpp",
        model_id="qwen-local",
        model_version="1",
        endpoint="http://127.0.0.1:8080",
        context_length=8192,
        temperature=0.2,
        max_output_tokens=1024,
        timeout_seconds=20,
    )
    assert len(config.canonical_config_hash()) == 64
    assert config.temperature == 0.2


def test_non_loopback_endpoint_is_refused():
    with pytest.raises(PermissionError):
        LocalModelConfig(provider="llamacpp", model_id="test", model_version="1", endpoint="http://example.com")


def test_valid_mock_response_is_parsed_and_validated(monkeypatch):
    config = LocalModelConfig(provider="llamacpp", model_id="test", model_version="1", endpoint="http://127.0.0.1:8080")
    adapter = LlamaCppAdapter(config)

    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self):
            return json.dumps({"choices": [{"message": {"content": '{"claims": [], "abstained": true}'}, "finish_reason": "stop"}]}).encode()

    monkeypatch.setattr("psychbench.local_model._open_loopback", lambda *args, **kwargs: Response())
    result = adapter.annotate({"task_id": "task_" + "a" * 32, "texts": []}, "Annotate only visible text", _schema())
    assert result["output"]["abstained"] is True
    assert result["inference"]["model_id"] == "test"


def test_invalid_json_is_explicit(monkeypatch):
    config = LocalModelConfig(provider="llamacpp", model_id="test", model_version="1", endpoint="http://127.0.0.1:8080")
    adapter = LlamaCppAdapter(config)

    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self):
            return json.dumps({"choices": [{"message": {"content": "not json"}, "finish_reason": "stop"}]}).encode()

    monkeypatch.setattr("psychbench.local_model._open_loopback", lambda *args, **kwargs: Response())
    with pytest.raises(InvalidJSONError):
        adapter.annotate({}, "Annotate", _schema())


def test_schema_failure_is_explicit(monkeypatch):
    config = LocalModelConfig(provider="llamacpp", model_id="test", model_version="1", endpoint="http://127.0.0.1:8080")
    adapter = LlamaCppAdapter(config)

    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self):
            return json.dumps({"choices": [{"message": {"content": '{"claims": "wrong"}'}, "finish_reason": "stop"}]}).encode()

    monkeypatch.setattr("psychbench.local_model._open_loopback", lambda *args, **kwargs: Response())
    with pytest.raises(SchemaValidationError):
        adapter.annotate({}, "Annotate", _schema())


def test_incomplete_generation_is_explicit(monkeypatch):
    config = LocalModelConfig(provider="llamacpp", model_id="test", model_version="1", endpoint="http://127.0.0.1:8080")
    adapter = LlamaCppAdapter(config)

    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self):
            return json.dumps({"choices": [{"message": {"content": '{"claims": []}'}, "finish_reason": "length"}]}).encode()

    monkeypatch.setattr("psychbench.local_model._open_loopback", lambda *args, **kwargs: Response())
    with pytest.raises(IncompleteGenerationError):
        adapter.annotate({}, "Annotate", _schema())

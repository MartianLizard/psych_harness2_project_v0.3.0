import os

import pytest

from psychbench.local_model import LlamaCppAdapter, LocalModelConfig, LocalModelError


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("PSYCHBENCH_LLAMA_ENDPOINT") or not os.environ.get("PSYCHBENCH_LLAMA_MODEL_ID"), reason="real llama.cpp server not configured")
def test_real_loopback_llama_server_annotation():
    endpoint = os.environ["PSYCHBENCH_LLAMA_ENDPOINT"]
    model_id = os.environ["PSYCHBENCH_LLAMA_MODEL_ID"]
    config = LocalModelConfig(
        provider="llamacpp",
        model_id=model_id,
        model_version=os.environ.get("PSYCHBENCH_LLAMA_MODEL_VERSION", "local"),
        endpoint=endpoint,
        timeout_seconds=float(os.environ.get("PSYCHBENCH_LLAMA_TIMEOUT", "30")),
        structured_output=True,
    )
    task = {
        "task_id": "task_" + "a" * 32,
        "texts": [{"text_id": "text_" + "b" * 32, "text": "I am worried today."}],
        "visible_metadata": {},
    }
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "required": ["claims", "abstained"],
        "properties": {"claims": {"type": "array"}, "abstained": {"type": "boolean"}},
        "additionalProperties": False,
    }
    try:
        result = LlamaCppAdapter(config).annotate(task, "Return JSON only. Include claims and abstained.", schema)
    except LocalModelError as exc:
        pytest.fail(f"configured local llama.cpp server failed: {type(exc).__name__}: {exc}")
    assert result["output"]["abstained"] is False or result["output"]["abstained"] is True

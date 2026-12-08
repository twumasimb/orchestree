from types import SimpleNamespace as NS

import pytest

from orchestree import usage
from orchestree.tool import Tool


@pytest.fixture(autouse=True)
def collecting():
    usage.enable()
    usage.reset()
    yield
    usage.reset()
    usage.enable(False)


def litellm_response(prompt=100, completion=20, reasoning=5, cached=None):
    return NS(usage=NS(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion,
                       completion_tokens_details=NS(reasoning_tokens=reasoning),
                       prompt_tokens_details=NS(cached_tokens=cached)))


def gemini_response():
    details = [NS(modality=NS(name="VIDEO"), token_count=900), NS(modality=NS(name="TEXT"), token_count=100)]
    return NS(usage_metadata=NS(prompt_token_count=1000, candidates_token_count=30, thoughts_token_count=200,
                                cached_content_token_count=None, total_token_count=1230,
                                prompt_tokens_details=details))


def test_litellm_entry():
    usage.from_litellm("composer", "gemini/x", litellm_response(), started=0.0)
    [call] = usage.drain()
    assert call["role"] == "composer" and call["tool"] is None and call["model"] == "gemini/x"
    assert (call["input"], call["output"], call["reasoning"], call["total"]) == (100, 20, 5, 120)
    assert "seconds" in call
    assert usage.drain() == []


def test_gemini_entry_splits_input_by_modality():
    usage.from_gemini("vlm", "gemini-3.6-flash", gemini_response())
    [call] = usage.drain()
    assert (call["input"], call["output"], call["reasoning"], call["total"]) == (1000, 30, 200, 1230)
    assert call["input_by_modality"] == {"video": 900, "text": 100}


def test_disabled_records_nothing():
    usage.enable(False)
    usage.from_litellm("composer", "m", litellm_response())
    assert usage.drain() == []


def test_missing_usage_never_raises():
    usage.from_litellm("composer", "m", NS())
    usage.from_gemini("vlm", "m", object())
    calls = usage.drain()
    assert all(c["input"] is None for c in calls)


def test_calls_inside_a_tool_are_attributed_to_it():
    def handler(x):
        usage.from_gemini("vlm", "g", gemini_response())
        return x
    tool = Tool(name="inspect_interval", description="", handler=handler, signature={"x": int})
    assert tool(x=1) == 1
    usage.from_litellm("summarizer", "m", litellm_response())
    first, second = usage.drain()
    assert first["tool"] == "inspect_interval" and second["tool"] is None


def test_totals_by_role_and_tool():
    usage.from_litellm("composer", "m", litellm_response(100, 20))
    usage.from_litellm("summarizer", "m", litellm_response(50, 10, reasoning=None))
    with usage.in_tool("inspect_interval"):
        usage.from_gemini("vlm", "g", gemini_response())
    t = usage.totals(usage.drain())
    assert t["all"]["calls"] == 3 and t["all"]["input"] == 1150
    assert t["summarizer"]["reasoning"] == 0
    assert t["vlm:inspect_interval"]["total"] == 1230

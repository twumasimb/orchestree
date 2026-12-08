"""Live smoke test: one task through planning, execution and the summary call.

Skipped unless the API key for the model is set. The model is
ORCHESTREE_TEST_MODEL, default claude-haiku-5-5 (reads ANTHROPIC_API_KEY).
One run is two short model calls: the plan and the summary.
"""
import os

import litellm
import pytest

from orchestree import Orchestrator, tool

MODEL = os.environ.get("ORCHESTREE_TEST_MODEL", "claude-haiku-5-5")
_ENV = litellm.validate_environment(model=MODEL)

pytestmark = pytest.mark.skipif(
    not _ENV["keys_in_environment"],
    reason=f"no API key for {MODEL}: set {' or '.join(_ENV['missing_keys'])}",
)


@tool(description="Adds two numbers together")
def add(a: int, b: int) -> int:
    return a + b


@tool(description="Multiplies a number by 2")
def double(x: int) -> int:
    return x * 2


def test_a_two_step_task_runs_end_to_end():
    orch = Orchestrator(model=MODEL, tools=[add, double], chat_mode=False)

    result = orch.run(task="Add a and b, then double the result.", inputs={"a": 5, "b": 3})

    assert result.status == "success", result.diagnostics()
    assert "16" in result.answer

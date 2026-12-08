"""Tests for Agent: name and description, bound to an orchestrator model."""

from types import SimpleNamespace as NS

import pytest

from orchestree import Orchestrator, tool
from orchestree.agent import Agent
from orchestree.tool import Tool


def test_agent_requires_name_and_description():
    with pytest.raises(ValueError):
        Agent(name="", description="A helper.")
    with pytest.raises(ValueError):
        Agent(name="helper", description="  ")


def test_agent_stores_name_and_description():
    analyst = Agent(
        name=" analyst ",
        description=" Analyze the numbers you are given. ",
    )
    assert analyst.name == "analyst"
    assert analyst.description == "Analyze the numbers you are given."
    assert not isinstance(analyst, Tool)


def test_to_tool_keeps_the_task_context_signature():
    analyst = Agent(name="analyst", description="Analyze numbers.", returns="str")
    bound = analyst.to_tool(model="gpt-4o-mini", api_key=None)
    assert isinstance(bound, Tool)
    assert callable(bound)
    assert bound.description == "Analyze numbers."
    assert bound.returns == "str"
    assert set(bound.signature) == {"task", "context"}


def test_orchestrator_binds_its_model_and_sends_description_as_system(monkeypatch):
    captured = {}

    def fake_completion(**kwargs):
        captured.update(kwargs)
        return NS(choices=[NS(message=NS(content="ok"))])

    monkeypatch.setattr("litellm.completion", fake_completion)
    agent = Agent(name="analyst", description="Analyze numbers.")
    orch = Orchestrator(
        model="gemini/gemini-2.5-flash",
        tools=[agent],
        api_key="orch-key",
    )

    assert orch.tools["analyst"](task="look", context={"n": 3}) == "ok"
    assert captured["model"] == "gemini/gemini-2.5-flash"
    assert captured["api_key"] == "orch-key"
    assert captured["messages"][0] == {"role": "system", "content": "Analyze numbers."}
    assert "Task: look" in captured["messages"][1]["content"]
    assert "n: 3" in captured["messages"][1]["content"]


def test_agent_model_and_key_override_the_orchestrator(monkeypatch):
    captured = {}

    def fake_completion(**kwargs):
        captured.update(kwargs)
        return NS(choices=[NS(message=NS(content="done"))])

    monkeypatch.setattr("litellm.completion", fake_completion)
    agent = Agent(
        name="dev",
        description="Write code.",
        model="gpt-4o",
        api_key="agent-key",
        temperature=0.2,
    )
    orch = Orchestrator(
        model="gemini/gemini-2.5-flash",
        tools=[agent],
        api_key="orch-key",
    )

    assert orch.tools["dev"](task="ship it", context="notes") == "done"
    assert captured["model"] == "gpt-4o"
    assert captured["api_key"] == "agent-key"
    assert captured["temperature"] == 0.2
    assert "info: notes" in captured["messages"][1]["content"]


def test_agent_reads_text_when_content_is_missing_or_a_list(monkeypatch):
    replies = iter([
        NS(choices=[NS(message=NS(content=None))]),
        NS(choices=[NS(message=NS(content=[{"text": "hello"}, "there"]))]),
    ])

    def fake_completion(**kwargs):
        return next(replies)

    monkeypatch.setattr("litellm.completion", fake_completion)
    bound = Agent(name="analyst", description="Analyze numbers.").to_tool(model="m", api_key=None)
    assert bound(task="t") == ""
    assert bound(task="t") == "hello there"


def test_agent_sits_beside_a_function_tool():
    @tool(description="Adds two numbers")
    def add(a: int, b: int) -> int:
        return a + b

    agent = Agent(name="analyst", description="Analyze numbers.")
    orch = Orchestrator(model="gpt-4o-mini", tools=[add, agent])
    assert set(orch.tools) == {"add", "analyst"}
    assert isinstance(orch.tools["add"], Tool)
    assert orch.tools["analyst"].description == "Analyze numbers."


def test_orchestrator_rejects_a_plain_function():
    def add(a, b):
        return a + b

    with pytest.raises(TypeError):
        Orchestrator(model="gpt-4o-mini", tools=[add])


def test_two_agents_keep_their_names():
    first = Agent(name="agent_a", description="Does task A.")
    second = Agent(name="agent_b", description="Does task B.")
    orch = Orchestrator(model="gpt-4o-mini", tools=[first, second])
    assert set(orch.tools) == {"agent_a", "agent_b"}

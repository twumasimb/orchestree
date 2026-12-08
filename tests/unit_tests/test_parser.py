import pytest

from orchestree.nodes.action import ActionNode
from orchestree.nodes.control import ParallelNode, SelectorNode, SequenceNode
from orchestree.runtime.parser import BTParser
from orchestree.tool import tool


@tool(description="Tool 1")
def tool1():
    return "result1"


@tool(description="Tool 2")
def tool2():
    return "result2"


def test_parser_simple_action():
    tools = {"tool1": tool1}
    parser = BTParser(tools)

    bt_json = {
        "type": "ACTION",
        "tool": "tool1",
        "params": {}
    }

    node = parser.parse(bt_json)

    assert isinstance(node, ActionNode)
    assert node.tool.name == "tool1"


def test_parser_sequence():
    tools = {"tool1": tool1, "tool2": tool2}
    parser = BTParser(tools)

    bt_json = {
        "type": "SEQUENCE",
        "children": [
            {"type": "ACTION", "tool": "tool1"},
            {"type": "ACTION", "tool": "tool2"}
        ]
    }

    node = parser.parse(bt_json)

    assert isinstance(node, SequenceNode)
    assert len(node.children) == 2
    assert isinstance(node.children[0], ActionNode)
    assert isinstance(node.children[1], ActionNode)


def test_parser_selector():
    tools = {"tool1": tool1, "tool2": tool2}
    parser = BTParser(tools)

    bt_json = {
        "type": "SELECTOR",
        "children": [
            {"type": "ACTION", "tool": "tool1"},
            {"type": "ACTION", "tool": "tool2"}
        ]
    }

    node = parser.parse(bt_json)

    assert isinstance(node, SelectorNode)
    assert len(node.children) == 2


def test_parser_parallel():
    tools = {"tool1": tool1, "tool2": tool2}
    parser = BTParser(tools)

    bt_json = {
        "type": "PARALLEL",
        "children": [
            {"type": "ACTION", "tool": "tool1"},
            {"type": "ACTION", "tool": "tool2"}
        ]
    }

    node = parser.parse(bt_json)

    assert isinstance(node, ParallelNode)
    assert len(node.children) == 2


def test_parser_unknown_tool():
    tools = {"tool1": tool1}
    parser = BTParser(tools)

    bt_json = {
        "type": "ACTION",
        "tool": "unknown_tool"
    }

    with pytest.raises(ValueError, match="Unknown tool"):
        parser.parse(bt_json)


def test_parser_with_params():
    tools = {"tool1": tool1}
    parser = BTParser(tools)

    bt_json = {
        "type": "ACTION",
        "tool": "tool1",
        "params": {"key": "value"}
    }

    node = parser.parse(bt_json)

    assert isinstance(node, ActionNode)
    assert node.params == {"key": "value"}


def test_parser_with_output_key():
    tools = {"tool1": tool1}
    parser = BTParser(tools)

    bt_json = {
        "type": "ACTION",
        "tool": "tool1",
        "params": {},
        "output_key": "final_answer"
    }

    node = parser.parse(bt_json)

    assert isinstance(node, ActionNode)
    assert node.output_key == "final_answer"


def test_parser_nested_structure():
    tools = {"tool1": tool1, "tool2": tool2}
    parser = BTParser(tools)

    bt_json = {
        "type": "SEQUENCE",
        "children": [
            {"type": "ACTION", "tool": "tool1"},
            {
                "type": "SELECTOR",
                "children": [
                    {"type": "ACTION", "tool": "tool2"},
                    {"type": "ACTION", "tool": "tool1"}
                ]
            }
        ]
    }

    node = parser.parse(bt_json)

    assert isinstance(node, SequenceNode)
    assert len(node.children) == 2
    assert isinstance(node.children[0], ActionNode)
    assert isinstance(node.children[1], SelectorNode)

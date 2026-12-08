from orchestree.blackboard import Blackboard
from orchestree.nodes.action import ActionNode
from orchestree.status import NodeStatus
from orchestree.tool import tool


def test_action_node_success():
    @tool(description="Returns a greeting")
    def greet(name: str) -> str:
        return f"Hello {name}"

    bb = Blackboard()
    bb.set("name", "Alice")

    action = ActionNode(greet, params={})
    status = action.tick(bb)

    assert status == NodeStatus.SUCCESS
    assert bb.has("greet_result")
    assert bb.get("greet_result") == "Hello Alice"


def test_action_node_with_params():
    @tool(description="Adds two numbers")
    def add(a: int, b: int) -> int:
        return a + b

    bb = Blackboard()
    bb.set("a", 5)

    action = ActionNode(add, params={"b": 3})
    status = action.tick(bb)

    assert status == NodeStatus.SUCCESS
    assert bb.get("add_result") == 8


def test_action_node_params_override_blackboard():
    @tool(description="Returns input")
    def echo(msg: str) -> str:
        return msg

    bb = Blackboard()
    bb.set("msg", "from_blackboard")

    action = ActionNode(echo, params={"msg": "from_params"})
    status = action.tick(bb)

    assert status == NodeStatus.SUCCESS
    assert bb.get("echo_result") == "from_params"


def test_action_node_with_output_key():
    @tool(description="Returns a value")
    def get_value() -> int:
        return 42

    bb = Blackboard()

    action = ActionNode(get_value, params={}, output_key="final_answer")
    status = action.tick(bb)

    assert status == NodeStatus.SUCCESS
    assert bb.has("final_answer")
    assert bb.get("final_answer") == 42


def test_action_node_failure_on_exception():
    @tool(description="Raises an error")
    def failing_tool() -> str:
        raise ValueError("Something went wrong")

    bb = Blackboard()

    action = ActionNode(failing_tool, params={})
    status = action.tick(bb)

    assert status == NodeStatus.FAILURE
    assert bb.has("error")
    assert "Something went wrong" in bb.get("error")

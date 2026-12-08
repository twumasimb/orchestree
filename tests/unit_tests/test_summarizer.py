from orchestree.blackboard import Blackboard
from orchestree.nodes.action import ActionNode
from orchestree.runtime.summarizer import ResponseSummarizer
from orchestree.tool import tool


def test_extract_leaf_node_data():
    """Test extracting data from leaf action nodes."""

    @tool(description="Test tool 1")
    def tool1(input_val: str) -> str:
        return f"processed_{input_val}"

    @tool(description="Test tool 2")
    def tool2(x: int) -> int:
        return x * 2

    bb = Blackboard()
    bb.set("input_val", "test", source="user_input")
    bb.set("x", 5, source="user_input")

    # Simulate action node execution
    action1 = ActionNode(tool1, params={}, output_key="result1")
    action1.tick(bb)

    action2 = ActionNode(tool2, params={}, output_key="result2")
    action2.tick(bb)

    # Create summarizer and extract data
    summarizer = ResponseSummarizer(model="gpt-4")
    leaf_data = summarizer.extract_leaf_node_data(bb)

    # Verify we got both action nodes
    assert len(leaf_data) == 2

    # Check first action node
    assert leaf_data[0]["node_name"] == "tool1"
    assert leaf_data[0]["status"] == "success"
    assert "result1" in leaf_data[0]["outputs"]
    assert leaf_data[0]["outputs"]["result1"] == "processed_test"

    # Check second action node
    assert leaf_data[1]["node_name"] == "tool2"
    assert leaf_data[1]["status"] == "success"
    assert "result2" in leaf_data[1]["outputs"]
    assert leaf_data[1]["outputs"]["result2"] == 10


def test_determine_execution_status_success():
    """Test determining execution status when all actions succeed."""

    @tool(description="Test tool")
    def test_tool() -> str:
        return "success"

    bb = Blackboard()
    action = ActionNode(test_tool, params={}, output_key="result")
    action.tick(bb)

    summarizer = ResponseSummarizer(model="gpt-4")
    status = summarizer.determine_execution_status(bb)

    assert status == "success"


def test_determine_execution_status_partial():
    """Test determining execution status when some actions fail."""

    @tool(description="Succeeds")
    def success_tool() -> str:
        return "success"

    @tool(description="Fails")
    def fail_tool() -> str:
        raise ValueError("Failed")

    bb = Blackboard()

    action1 = ActionNode(success_tool, params={}, output_key="result1")
    action1.tick(bb)

    action2 = ActionNode(fail_tool, params={}, output_key="result2")
    action2.tick(bb)

    summarizer = ResponseSummarizer(model="gpt-4")
    status = summarizer.determine_execution_status(bb)

    assert status == "partial"


def test_determine_execution_status_failure():
    """Test determining execution status when all actions fail."""

    @tool(description="Fails")
    def fail_tool() -> str:
        raise ValueError("Failed")

    bb = Blackboard()

    action = ActionNode(fail_tool, params={}, output_key="result")
    action.tick(bb)

    summarizer = ResponseSummarizer(model="gpt-4")
    status = summarizer.determine_execution_status(bb)

    assert status == "failure"


def test_build_summarization_prompt():
    """Test building the summarization prompt."""

    @tool(description="Test tool")
    def test_tool(input_val: str) -> str:
        return f"processed_{input_val}"

    bb = Blackboard()
    bb.set("input_val", "test", source="user_input")

    action = ActionNode(test_tool, params={}, output_key="result")
    action.tick(bb)

    summarizer = ResponseSummarizer(model="gpt-4")
    leaf_data = summarizer.extract_leaf_node_data(bb)

    prompt = summarizer.build_summarization_prompt(
        query="Process the test input",
        leaf_data=leaf_data,
        execution_status="success"
    )

    # Verify prompt contains key elements
    assert "Process the test input" in prompt
    assert "SUCCESS" in prompt.upper()
    assert "test_tool" in prompt
    assert "processed_test" in prompt


def test_extract_leaf_data_filters_control_nodes():
    """Test that extract_leaf_node_data only returns ACTION nodes."""

    @tool(description="Test tool")
    def test_tool() -> str:
        return "result"

    bb = Blackboard()

    # Simulate action node execution
    action = ActionNode(test_tool, params={}, output_key="result")
    action.tick(bb)

    # Manually add a non-ACTION node to the trace (simulating control flow node)
    bb.log_trace("sequence_node", "SequenceNode", "success", 0.001)
    bb.log_trace("condition_node", "ConditionNode", "success", 0.001)

    summarizer = ResponseSummarizer(model="gpt-4")
    leaf_data = summarizer.extract_leaf_node_data(bb)

    # Should only have the ActionNode, not the control flow nodes
    assert len(leaf_data) == 1
    assert leaf_data[0]["node_name"] == "test_tool"


def test_extract_leaf_data_excludes_errors_from_successful_nodes():
    """Test that error outputs are excluded from successful nodes."""

    @tool(description="Test tool")
    def test_tool() -> str:
        return "success"

    bb = Blackboard()

    action = ActionNode(test_tool, params={}, output_key="result")
    action.tick(bb)

    # Manually add an error entry (though this shouldn't happen in practice for successful nodes)
    bb.set("error", "some error", source="test_tool")

    summarizer = ResponseSummarizer(model="gpt-4")
    leaf_data = summarizer.extract_leaf_node_data(bb)

    # The error key should not be in outputs
    assert "error" not in leaf_data[0]["outputs"]
    assert "result" in leaf_data[0]["outputs"]


@tool(description="Square a number", returns="number")
def square(x: float) -> float:
    if x < 0:
        raise ValueError("negative input")
    return x * x


def test_a_repeated_tool_gives_each_node_only_its_own_output():
    # The calculator's hypotenuse tree calls power twice. Each node used to
    # list both writes, so the summary prompt showed every output twice.
    bb = Blackboard()
    ActionNode(square, params={"x": 3}, output_key="a_sq").tick(bb)
    ActionNode(square, params={"x": 4}, output_key="b_sq").tick(bb)

    leaf_data = ResponseSummarizer(model="m").extract_leaf_node_data(bb)

    assert [n["outputs"] for n in leaf_data] == [{"a_sq": 9}, {"b_sq": 16}]
    prompt = ResponseSummarizer(model="m").build_summarization_prompt("q", leaf_data, "success")
    assert prompt.count("a_sq") == 1 and prompt.count("b_sq") == 1


def test_a_failed_repeat_shows_its_error_not_the_earlier_output():
    bb = Blackboard()
    ActionNode(square, params={"x": 3}, output_key="a_sq").tick(bb)
    ActionNode(square, params={"x": -1}, output_key="b_sq").tick(bb)
    ActionNode(square, params={"x": 5}, output_key="c_sq").tick(bb)

    leaf_data = ResponseSummarizer(model="m").extract_leaf_node_data(bb)

    assert [n["status"] for n in leaf_data] == ["success", "failure", "success"]
    assert leaf_data[0]["outputs"] == {"a_sq": 9}
    assert leaf_data[1]["outputs"] == {"error": "negative input"}
    assert leaf_data[2]["outputs"] == {"c_sq": 25}


# Which writes belong to which node: edge cases.

@tool(description="Echo a value")
def user_input(text: str) -> str:
    return f"tool:{text}"


def test_a_tool_named_user_input_does_not_take_the_inputs():
    bb = Blackboard()
    bb.set("text", "from-user", source="user_input")
    ActionNode(user_input, params={"text": "x"}, output_key="out").tick(bb)

    leaf = ResponseSummarizer(model="m").extract_leaf_node_data(bb)

    assert leaf[0]["outputs"] == {"out": "tool:x"}


def test_output_key_named_error_is_kept_on_success():
    bb = Blackboard()
    ActionNode(square, params={"x": 3}, output_key="error").tick(bb)

    leaf = ResponseSummarizer(model="m").extract_leaf_node_data(bb)

    assert leaf[0]["status"] == "success" and leaf[0]["outputs"] == {"error": 9}


def test_a_stray_write_before_the_tick_is_not_claimed():
    bb = Blackboard()
    bb.set("error", "stale", source="square")
    ActionNode(square, params={"x": 3}, output_key="r").tick(bb)

    leaf = ResponseSummarizer(model="m").extract_leaf_node_data(bb)

    assert leaf[0]["outputs"] == {"r": 9}


def test_a_tool_named_user_input_writing_an_input_key_gets_its_own_write():
    # The input and the tool write share source and key.
    bb = Blackboard()
    bb.set("text", "from-user", source="user_input")
    ActionNode(user_input, params={"text": "x"}, output_key="text").tick(bb)

    leaf = ResponseSummarizer(model="m").extract_leaf_node_data(bb)

    assert leaf[0]["outputs"] == {"text": "tool:x"}


def test_a_failure_after_a_stale_error_write_reports_its_own_error():
    # A stray "error" from the same source must not stand in
    # for the node's own failure.
    bb = Blackboard()
    bb.set("error", "stale", source="square")
    ActionNode(square, params={"x": -1}, output_key="r").tick(bb)

    leaf = ResponseSummarizer(model="m").extract_leaf_node_data(bb)

    assert leaf[0]["status"] == "failure" and leaf[0]["outputs"] == {"error": "negative input"}


def test_chat_mode_history_keeps_each_turn_on_its_own_node():
    bb = Blackboard()  # one blackboard across two turns, as chat_mode keeps it
    bb.set("text", "u1", source="user_input")
    ActionNode(user_input, params={"text": "t1"}, output_key="out").tick(bb)
    bb.set("text", "u2", source="user_input")
    ActionNode(user_input, params={"text": "t2"}, output_key="out").tick(bb)

    leaf = ResponseSummarizer(model="m").extract_leaf_node_data(bb)

    assert [n["outputs"] for n in leaf] == [{"out": "tool:t1"}, {"out": "tool:t2"}]

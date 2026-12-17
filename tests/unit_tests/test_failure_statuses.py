"""A tool can declare result statuses that mean it failed: its node writes the result and returns FAILURE."""
from orchestree.blackboard import Blackboard
from orchestree.nodes.action import ActionNode
from orchestree.nodes.control import ParallelNode, SelectorNode, SequenceNode
from orchestree.planning.composer import BTComposer
from orchestree.runtime.summarizer import ResponseSummarizer
from orchestree.status import NodeStatus
from orchestree.tool import Tool, tool


def make_inspect(status):
    @tool(description="Inspects an interval", returns={"status": "ok | insufficient_evidence", "answer?": "str"},
          failure_statuses=["insufficient_evidence", "not_found"])
    def inspect(window: str) -> dict:
        return {"status": status, "answer": None if status != "ok" else f"seen in {window}",
                "observations": f"looked at {window}"}
    return inspect


def test_a_declared_failure_status_fails_the_node_and_keeps_the_result():
    bb = Blackboard()
    node = ActionNode(make_inspect("insufficient_evidence"), params={"window": "0-10"}, output_key="look")
    assert node.tick(bb) == NodeStatus.FAILURE
    assert bb.get("look")["observations"] == "looked at 0-10"
    assert not bb.has("error")
    entry = bb.get_trace()[-1]
    assert entry["status"] == "failure"
    assert entry["details"]["error_type"] == "ToolStatus"
    assert "insufficient_evidence" in entry["details"]["error"]


def test_any_other_status_succeeds():
    bb = Blackboard()
    assert ActionNode(make_inspect("ok"), params={"window": "0-10"}, output_key="look").tick(bb) \
        == NodeStatus.SUCCESS


def test_a_tool_without_failure_statuses_never_fails_on_status():
    @tool(description="Returns a status", returns={"status": "str"})
    def plain() -> dict:
        return {"status": "insufficient_evidence"}
    assert plain.failure_statuses == frozenset()
    assert ActionNode(plain, params={}, output_key="x").tick(Blackboard()) == NodeStatus.SUCCESS


def test_non_dict_results_and_other_status_keys():
    t = Tool(name="t", description="d", handler=lambda: "insufficient_evidence", signature={},
             failure_statuses=["insufficient_evidence"])
    assert t.failed_status("insufficient_evidence") is None
    k = Tool(name="k", description="d", handler=lambda: None, signature={},
             failure_statuses={"empty"}, status_key="state")
    assert k.failed_status({"state": "empty"}) == "empty"
    assert k.failed_status({"status": "empty"}) is None


def test_a_selector_falls_back_after_a_failure_status():
    bb = Blackboard()
    tree = SelectorNode([
        SequenceNode([ActionNode(make_inspect("insufficient_evidence"), params={"window": "narrow"},
                                 output_key="look")]),
        ActionNode(make_inspect("ok"), params={"window": "wide"}, output_key="look"),
    ])
    assert tree.tick(bb) == NodeStatus.SUCCESS
    assert bb.get("look")["answer"] == "seen in wide"
    assert [e["status"] for e in bb.get_trace() if e["type"] == "ActionNode"] == ["failure", "success"]


def test_a_parallel_still_runs_every_branch():
    bb = Blackboard()
    tree = ParallelNode([ActionNode(make_inspect("insufficient_evidence"), params={"window": "a"}, output_key="a"),
                         ActionNode(make_inspect("ok"), params={"window": "b"}, output_key="b")])
    assert tree.tick(bb) == NodeStatus.FAILURE      # failure_policy ANY
    assert bb.get("b")["answer"] == "seen in b"     # the other branch still ran


def test_the_summarizer_shows_the_failure_and_the_evidence():
    bb = Blackboard()
    ActionNode(make_inspect("insufficient_evidence"), params={"window": "0-10"}, output_key="look").tick(bb)
    leaf = ResponseSummarizer(model="m").extract_leaf_node_data(bb)[0]
    assert leaf["status"] == "failure"
    assert "insufficient_evidence" in leaf["outputs"]["error"]
    assert leaf["outputs"]["look"]["observations"] == "looked at 0-10"


def test_the_tool_card_names_the_failure_statuses():
    card = BTComposer.format_tool("inspect", make_inspect("ok"))
    assert card.endswith("Fails (its node returns FAILURE) when status is insufficient_evidence | not_found.")
    @tool(description="Plain")
    def plain() -> str:
        return ""
    assert "Fails" not in BTComposer.format_tool("plain", plain)

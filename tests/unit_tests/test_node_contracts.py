"""Node contracts: tool checks and ensures clauses fail an ACTION after it writes its result."""
import json

import pytest

from orchestree.blackboard import Blackboard
from orchestree.nodes.action import ActionNode
from orchestree.nodes.condition_evaluator import get_evaluator
from orchestree.nodes.control import SelectorNode, SequenceNode
from orchestree.planning.composer import BTComposer
from orchestree.planning.validator import PlanValidator, validate_bt_structure
from orchestree.result import ExecutionResult
from orchestree.runtime.parser import BTParser
from orchestree.runtime.summarizer import ResponseSummarizer
from orchestree.status import NodeStatus
from orchestree.tool import tool
from orchestree.verification import ClauseResult, VerificationReport

INSPECT_RETURNS = {"status": "ok | not_found | insufficient_evidence", "answer?": "str",
                   "interval": ["float"], "observations": ["str"]}


def both_ends(params, result, blackboard):
    if (params.get("start") is None) != (params.get("end") is None):
        return "the window has only one end"
    return None


def inside_video(params, result, blackboard):
    start, end = result["interval"]
    if start < 0 or end > blackboard.get("duration"):
        return f"window {start}-{end} lies outside the video (0-{blackboard.get('duration')}s)"
    return None


def make_inspect(status="ok", checks=(), observations=("a red jacket",)):
    @tool(description="Inspects a window", returns=INSPECT_RETURNS,
          failure_statuses=["insufficient_evidence"], checks=list(checks))
    def inspect(query: str, start: float | None = None, end: float | None = None) -> dict:
        lo = 0.0 if start is None else start
        hi = (lo + 30.0) if end is None else end
        return {"status": status, "answer": "red" if status == "ok" else None,
                "interval": [lo, hi], "observations": list(observations)}
    return inspect


def details(bb):
    return bb.get_trace()[-1]["details"]


# ----------------------------------------------------------------- ops

@pytest.mark.parametrize(("op", "key", "value", "expected"), [
    ("between", "x", [1, 5], True), ("between", "x", [4, 5], False), ("between", "x", [3, 3], True),
    ("len_gt", "items", 1, True), ("len_gt", "items", 2, False), ("len_gt", "none", 0, False),
    ("matches", "text", r"^\d{2}:\d{2}$", True), ("matches", "text", "jacket", False),
    ("between", "missing", [0, 1], False),
])
def test_new_operators(op, key, value, expected):
    bb = Blackboard()
    bb.set("x", 3)
    bb.set("items", ["a", "b"])
    bb.set("none", None)
    bb.set("text", "12:30")
    assert get_evaluator().evaluate(bb, {"op": op, "key": key, "value": value}) is expected


def test_new_operators_reject_bad_values():
    bb = Blackboard()
    bb.set("x", "three")
    with pytest.raises(ValueError, match="between"):
        get_evaluator().evaluate(bb, {"op": "between", "key": "x", "value": [0, 5]})
    with pytest.raises(ValueError, match="len_gt"):
        get_evaluator().evaluate(bb, {"op": "len_gt", "key": "x", "value": "1"})


# ----------------------------------------------------------- tool checks

def test_a_tool_check_sees_the_arguments_actually_used_and_fails_the_node():
    bb = Blackboard()
    node = ActionNode(make_inspect(checks=[both_ends]), {"query": "jacket", "start": 10},
                      output_key="look")
    assert node.tick(bb) == NodeStatus.FAILURE
    assert bb.get("look")["status"] == "ok"          # the result stays as evidence
    assert not bb.has("error")
    d = details(bb)
    assert d["error_type"] == "ContractViolation"
    assert "only one end" in d["error"]
    assert d["checks"][-1] == {"kind": "tool_check", "name": "both_ends", "held": False,
                               "node": "inspect", "source": "tool",
                               "message": "the window has only one end"}


def test_held_checks_succeed_and_are_reported():
    bb = Blackboard()
    bb.set("duration", 60.0)
    node = ActionNode(make_inspect(checks=[both_ends, inside_video]),
                      {"query": "jacket", "start": 10, "end": 20}, output_key="look")
    assert node.tick(bb) == NodeStatus.SUCCESS
    checks = details(bb)["checks"]
    assert [c["name"] for c in checks] == ["status not in ['insufficient_evidence']", "both_ends",
                                           "inside_video"]
    assert all(c["held"] for c in checks)


def test_a_check_that_raises_counts_as_violated_and_names_its_exception():
    def broken(params, result, blackboard):
        return blackboard.get("duration")     # no such key: KeyError

    bb = Blackboard()
    node = ActionNode(make_inspect(checks=[broken]), {"query": "q"}, output_key="look")
    assert node.tick(bb) == NodeStatus.FAILURE
    assert "check broken raised KeyError" in details(bb)["error"]


def test_a_check_returning_false_is_violated_and_true_holds():
    bb = Blackboard()
    node = ActionNode(make_inspect(checks=[lambda p, r, b: True, lambda p, r, b: False]),
                      {"query": "q"}, output_key="look")
    assert node.tick(bb) == NodeStatus.FAILURE
    held = [c["held"] for c in details(bb)["checks"]]
    assert held == [True, True, False]


def test_checks_must_be_callable():
    with pytest.raises(ValueError, match="callable"):
        tool(description="d", checks=["not a function"])(lambda: None)


def test_a_tool_check_runs_once_per_call():
    calls = []

    def counting(params, result, blackboard):
        calls.append(1)

    bb = Blackboard()
    ActionNode(make_inspect(checks=[counting]), {"query": "q"}, output_key="a").tick(bb)
    ActionNode(make_inspect(checks=[counting]), {"query": "q"}, output_key="b").tick(bb)
    assert len(calls) == 2


# --------------------------------------------------------------- ensures

def test_ensures_with_out_resolves_to_the_nodes_own_key():
    bb = Blackboard()
    node = ActionNode(make_inspect(), {"query": "q"}, output_key="look",
                      ensures=[{"op": "equals", "key": "$out.status", "value": "ok"},
                               {"op": "len_gt", "key": "$out.observations", "value": 0}])
    assert node.tick(bb) == NodeStatus.SUCCESS
    names = [c["name"] for c in details(bb)["checks"] if c["kind"] == "ensures"]
    assert names == ["equals $out.status ok", "len_gt $out.observations 0"]


def test_out_without_an_output_key_is_the_default_key():
    node = ActionNode(make_inspect(), {"query": "q"})
    assert node.resolve_out("$out") == "inspect_result"
    assert node.resolve_out("$out.status") == "inspect_result.status"
    assert node.resolve_out("$out[0]") == "inspect_result[0]"
    assert node.resolve_out("other.status") == "other.status"


def test_a_violated_ensures_fails_the_node_with_what_it_saw():
    bb = Blackboard()
    node = ActionNode(make_inspect(status="not_found"), {"query": "q"}, output_key="look",
                      ensures=[{"op": "equals", "key": "$out.status", "value": "ok"}])
    assert node.tick(bb) == NodeStatus.FAILURE
    d = details(bb)
    assert d["error_type"] == "ContractViolation"
    ensures = next(c for c in d["checks"] if c["kind"] == "ensures")
    assert ensures["seen"] == "not_found"
    assert ensures["source"] == "planner"
    assert ensures["clause"] == {"op": "equals", "key": "$out.status", "value": "ok"}


def test_every_clause_is_reported_even_after_the_first_fails():
    bb = Blackboard()
    node = ActionNode(make_inspect(status="insufficient_evidence", checks=[both_ends],
                                   observations=()),
                      {"query": "q", "end": 4}, output_key="look",
                      ensures=[{"op": "len_gt", "key": "$out.observations", "value": 0},
                               {"op": "equals", "key": "$out.status", "value": "ok"}])
    assert node.tick(bb) == NodeStatus.FAILURE
    checks = details(bb)["checks"]
    assert [c["kind"] for c in checks] == ["status", "tool_check", "ensures", "ensures"]
    assert not any(c["held"] for c in checks)
    assert details(bb)["error"].count(";") == 3


def test_an_unevaluable_clause_is_violated_not_raised():
    bb = Blackboard()
    node = ActionNode(make_inspect(), {"query": "q"}, output_key="look",
                      ensures=[{"op": "gt", "key": "$out.status", "value": 1}])
    assert node.tick(bb) == NodeStatus.FAILURE
    assert "could not be evaluated" in details(bb)["error"]


def test_a_status_failure_alone_keeps_its_02_error_type():
    bb = Blackboard()
    node = ActionNode(make_inspect(status="insufficient_evidence"), {"query": "q"}, output_key="x")
    assert node.tick(bb) == NodeStatus.FAILURE
    assert details(bb)["error_type"] == "ToolStatus"


def test_a_selector_falls_back_when_a_contract_fails():
    bb = Blackboard()
    first = ActionNode(make_inspect(status="not_found"), {"query": "narrow"}, output_key="narrow",
                       ensures=[{"op": "equals", "key": "$out.status", "value": "ok"}])
    second = ActionNode(make_inspect(), {"query": "wide"}, output_key="wide")
    assert SelectorNode([SequenceNode([first]), second]).tick(bb) == NodeStatus.SUCCESS
    assert bb.get("narrow")["status"] == "not_found" and bb.get("wide")["status"] == "ok"


def test_a_tree_without_contracts_runs_as_in_02():
    bb = Blackboard()

    @tool(description="d")
    def plain() -> dict:
        return {"status": "anything"}
    assert ActionNode(plain, {}, output_key="p").tick(bb) == NodeStatus.SUCCESS
    assert "checks" not in details(bb)


# ------------------------------------------------- parser and summarizer

def test_the_parser_passes_ensures_to_the_node():
    clause = {"op": "equals", "key": "$out.status", "value": "ok"}
    node = BTParser({"inspect": make_inspect()}).parse(
        {"type": "ACTION", "tool": "inspect", "params": {"query": "q"}, "output_key": "look",
         "ensures": [clause]})
    assert node.ensures == [clause]


def test_the_summarizer_keeps_the_evidence_of_a_contract_violation():
    bb = Blackboard()
    ActionNode(make_inspect(checks=[both_ends]), {"query": "q", "start": 3},
               output_key="look").tick(bb)
    leaf = ResponseSummarizer(model="m").extract_leaf_node_data(bb)[0]
    assert leaf["status"] == "failure"
    assert leaf["outputs"]["look"]["answer"] == "red"
    assert "only one end" in leaf["outputs"]["error"]


# ---------------------------------------------------------------- report

def test_the_result_collects_every_check_from_the_trace_and_round_trips():
    bb = Blackboard()
    ActionNode(make_inspect(status="not_found", checks=[both_ends]), {"query": "q"},
               output_key="look",
               ensures=[{"op": "equals", "key": "$out.status", "value": "ok"}]).tick(bb)
    result = ExecutionResult(answer="a", duration=0.1, bt_json={}, trace=bb.get_trace(),
                             blackboard=bb)
    report = result.verification
    assert [r.kind for r in report.results] == ["status", "tool_check", "ensures"]
    assert [r.name for r in report.violated] == ["equals $out.status ok"]
    assert report.ok is False and result.answer_status is None
    data = json.loads(json.dumps(result.diagnostics()))["verification"]
    assert data["counts"] == {"checked": 3, "violated": 1}
    again = VerificationReport.from_dict(data)
    assert [r.to_dict() for r in again.results] == [r.to_dict() for r in report.results]


def test_clause_result_previews_large_values():
    r = ClauseResult(kind="ensures", name="n", held=False, seen=list(range(500)))
    assert len(r.to_dict()["seen"]) <= 200


# ------------------------------------------------------------- validator

def validator():
    return PlanValidator({"inspect": make_inspect()})


def action(**extra):
    return {"type": "ACTION", "tool": "inspect", "params": {"query": "q"}, "output_key": "look",
            **extra}


def test_structure_rejects_malformed_ensures():
    for bad, message in [("x", "must be a list"), (["x"], "must be an object"),
                         ([{"op": "equals"}], "must have 'op' and 'key'"),
                         ([{"op": "nearly", "key": "$out"}], "must be one of"),
                         ([{"op": "equals", "key": "$out.status"}], "must have 'value'"),
                         ([{"op": "between", "key": "$out.x", "value": [5, 1]}], "low <= high"),
                         ([{"op": "matches", "key": "$out.x", "value": "("}], "regular expression")]:
        with pytest.raises(ValueError, match=message):
            validate_bt_structure(action(ensures=bad))


def test_validator_accepts_good_ensures():
    report = validator().validate(action(ensures=[
        {"op": "equals", "key": "$out.status", "value": "ok"},
        {"op": "len_gt", "key": "$out.observations", "value": 0}]))
    assert report.ok, report.errors
    assert not report.warnings


def test_validator_rejects_an_ensures_field_the_tool_does_not_return():
    report = validator().validate(action(ensures=[{"op": "exists", "key": "$out.verdict"}]))
    assert any("no field 'verdict'" in e for e in report.errors)


def test_validator_rejects_an_ensures_on_a_key_not_yet_written():
    report = validator().validate(action(ensures=[{"op": "exists", "key": "later.status"}]))
    assert any("not on the blackboard after this node" in e for e in report.errors)


def test_validator_rejects_clauses_that_cannot_fail_or_cannot_hold():
    cannot_fail = validator().validate(action(ensures=[{"op": "exists", "key": "$out"}]))
    assert any("can never fail" in e for e in cannot_fail.errors)
    cannot_hold = validator().validate(action(ensures=[
        {"op": "equals", "key": "$out.status", "value": "success"}]))
    assert any("can never hold" in e and "not_found" in e for e in cannot_hold.errors)
    always = validator().validate(action(ensures=[
        {"op": "not_equals", "key": "$out.status", "value": "done"}]))
    assert any("can never fail" in e for e in always.errors)


def test_validator_flags_misspelled_fields_and_warns_on_other_unknown_ones():
    report = validator().validate(action(ensure=[{"op": "exists", "key": "$out.status"}]))
    assert any("unknown field 'ensure'; did you mean 'ensures'" in e for e in report.errors)
    report = validator().validate(action(output="x"))
    assert any("did you mean 'output_key'" in e for e in report.errors)
    report = validator().validate(action(priority=3))
    assert report.ok
    assert any("field 'priority' is not one orchestree reads" in w for w in report.warnings)


def test_notes_and_names_on_nodes_pass_quietly():
    tree = {"type": "SEQUENCE", "name": "main", "reasoning": "why",
            "children": [action(name="look first")]}
    report = validator().validate(tree)
    assert report.ok and not any("field" in w for w in report.warnings)


def test_a_custom_registered_operator_passes_structure():
    get_evaluator().register_operator("is_even", lambda bb, k, v: bb.get(k) % 2 == 0)
    try:
        assert validate_bt_structure({"type": "CONDITION", "cond": {"op": "is_even", "key": "n"}})
    finally:
        get_evaluator()._operators.pop("is_even")


# ---------------------------------------------------------------- prompt

def test_the_contracts_section_is_off_by_default_and_on_when_asked():
    tools = {"inspect": make_inspect()}
    plain = BTComposer(model="m")._build_prompt("task", tools, ["video"])
    assert "NODE CONTRACTS" not in plain and "ensures" not in plain
    with_contracts = BTComposer(model="m", node_contracts=True)._build_prompt("task", tools, ["video"])
    assert with_contracts.index("NODE CONTRACTS") < with_contracts.index("AVAILABLE TOOLS")
    assert '"$out.status"' in with_contracts
    custom = BTComposer(model="m", system_prompt="Plan with {tools}.",
                        node_contracts=True)._build_prompt("task", tools, ["video"])
    assert "NODE CONTRACTS" in custom and "- inspect(" in custom


def test_a_misspelled_ensures_is_repaired_and_then_enforced(monkeypatch):
    from types import SimpleNamespace

    from orchestree import Orchestrator

    def reply(text):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    clause = {"op": "equals", "key": "$out.status", "value": "ok"}
    bad = json.dumps(action(ensure=[clause]))
    good = json.dumps({"type": "SELECTOR", "children": [
        {"type": "ACTION", "tool": "inspect", "params": {"query": "jacket close up"},
         "output_key": "narrow", "ensures": [clause]},
        {"type": "ACTION", "tool": "inspect", "params": {"query": "jacket, whole frame"},
         "output_key": "wide"}]})
    prompts = []

    def plan(**kw):
        prompts.append(kw["messages"])
        return reply(bad if len(prompts) == 1 else good)

    monkeypatch.setattr("orchestree.planning.composer.completion", plan)
    monkeypatch.setattr("orchestree.runtime.summarizer.completion", lambda **kw: reply("done"))
    orch = Orchestrator(model="m", tools=[make_inspect(status="not_found")], validate=True,
                        node_contracts=True)
    result = orch.run("find the jacket", {"video": "v.mp4"})
    assert "NODE CONTRACTS" in prompts[0][0]["content"]
    assert "did you mean 'ensures'" in prompts[1][-1]["content"]
    assert result.validation.ok
    violated = result.verification.violated
    assert [(r.node, r.name) for r in violated] == [("inspect", "equals $out.status ok")]
    assert result.blackboard.has("wide")

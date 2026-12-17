"""Recovery after the whole tree fails: grow at the failed node, retry it, or replan.

The tools are stubs with call counters, so the tests can see which nodes ran
again and which kept their result.
"""
import json
from collections import Counter
from types import SimpleNamespace

import pytest

from orchestree import Orchestrator, tool
from orchestree.blackboard import Blackboard
from orchestree.runtime.parser import BTParser
from orchestree.runtime.recovery import (
    CHECK_NAME,
    certainly_writes,
    later_reads,
    tree_to_json,
)
from orchestree.runtime.summarizer import ResponseSummarizer

CALLS: Counter = Counter()
INSPECT = {"status": "ok | not_found", "answer?": "str", "observations": ["str"]}


@pytest.fixture(autouse=True)
def _reset():
    CALLS.clear()
    FLAKY["left"] = 1


@tool(description="Finds moments matching a query", returns={"status": "ok | not_found",
                                                             "best": {"start": "float", "end": "float"}})
def locate(query: str) -> dict:
    CALLS["locate"] += 1
    return {"status": "ok", "best": {"start": 10.0, "end": 14.0}}


@tool(description="Inspects a window of the video", returns=INSPECT, failure_statuses=["not_found"])
def inspect(query: str, start: float | None = None, end: float | None = None) -> dict:
    CALLS["inspect"] += 1
    if "whole" in query or start is None:
        return {"status": "ok", "answer": "red", "observations": ["a red jacket"]}
    return {"status": "not_found", "observations": ["nothing in 10-14s"]}


@tool(description="Counts people in the answer", returns={"count": "int"})
def count(text: str) -> dict:
    CALLS["count"] += 1
    return {"count": 1}


@tool(description="Transcribes speech", returns="str")
def transcribe(video: str) -> str:
    CALLS["transcribe"] += 1
    return "hello there"


@tool(description="Summarizes text", returns="str")
def summarize(transcript: str) -> str:
    CALLS["summarize"] += 1
    return f"summary of {transcript}"


@tool(description="Reads a caption", returns="str")
def caption(video: str) -> str:
    CALLS["caption"] += 1
    return "no fields here"


FLAKY = {"left": 1}


@tool(description="Fails once, then works", returns={"status": "str"})
def flaky(query: str) -> dict:
    CALLS["flaky"] += 1
    if FLAKY["left"] > 0:
        FLAKY["left"] -= 1
        raise ConnectionError("timeout")
    return {"status": "ok"}


TOOLS = [locate, inspect, count, transcribe, summarize, caption, flaky]

STOPS_AT_INSPECT = {"type": "SEQUENCE", "children": [
    {"type": "ACTION", "tool": "locate", "params": {"query": "jacket"}, "output_key": "jm"},
    {"type": "ACTION", "tool": "inspect", "params": {"query": "jacket colour",
                                                     "start": "jm.best.start", "end": "jm.best.end"},
     "output_key": "look", "ensures": [{"op": "equals", "key": "$out.status", "value": "ok"}]},
    {"type": "ACTION", "tool": "count", "params": {"text": "look.answer"}, "output_key": "n"}]}

WIDER = {"type": "ACTION", "tool": "inspect", "params": {"query": "jacket colour, whole video"},
         "output_key": "look"}


def reply(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def planner(monkeypatch, *replies):
    """Stub the planner: each call returns the next reply. Returns the prompts it got."""
    prompts = []

    def fake(**kw):
        prompts.append(kw["messages"])
        return reply(replies[min(len(prompts) - 1, len(replies) - 1)])

    monkeypatch.setattr("orchestree.planning.composer.completion", fake)
    monkeypatch.setattr("orchestree.runtime.summarizer.completion", lambda **kw: reply("done"))
    return prompts


def orch(**kw):
    return Orchestrator(model="m", tools=TOOLS, **kw)


# ------------------------------------------------------------------- off

def test_without_recovery_a_failed_tree_stops_as_in_02(monkeypatch):
    prompts = planner(monkeypatch, json.dumps(WIDER))
    result = orch().run("What colour is the jacket?", {"video": "v.mp4"}, plan=STOPS_AT_INSPECT)
    assert result.status == "failure" and result.recoveries == []
    assert prompts == [] and CALLS["count"] == 0


def test_the_planners_own_fallback_runs_first_and_no_growth_happens(monkeypatch):
    prompts = planner(monkeypatch, json.dumps(WIDER))
    tree = {"type": "SELECTOR", "children": [STOPS_AT_INSPECT, {**WIDER, "output_key": "look2"}]}
    result = orch(recovery="grow").run("q", {"video": "v.mp4"}, plan=tree)
    assert result.status == "success" and result.recoveries == [] and prompts == []


# ------------------------------------------------------------------ grow

def test_grow_replaces_the_failed_node_and_keeps_what_already_ran(monkeypatch):
    planner(monkeypatch, json.dumps(WIDER))
    result = orch(recovery="grow").run("What colour is the jacket?", {"video": "v.mp4"},
                                       plan=STOPS_AT_INSPECT)
    assert result.status == "success"
    assert CALLS == Counter(locate=1, inspect=2, count=1)      # locate did not run again
    (rec,) = result.recoveries
    assert rec["strategy"] == "grow" and rec["trigger"] == "contract"
    assert rec["key"] == "look" and rec["outcome"] == "recovered"
    assert "equals look.status ok" in rec["goal"] and "not_equals look.status not_found" in rec["goal"]
    assert rec["subtree"] == WIDER
    # The tree as it finally ran: SELECTOR[failed node, SEQUENCE[subtree, checks]].
    grown = result.show_bt()["children"][1]
    assert grown["type"] == "SELECTOR"
    assert grown["children"][0]["params"]["start"] == "jm.best.start"
    branch = grown["children"][1]
    assert branch["children"][0] == WIDER
    assert all(c["name"] == CHECK_NAME for c in branch["children"][1:])
    assert result.initial_bt_json == STOPS_AT_INSPECT
    assert result.blackboard.get("n") == {"count": 1}


def test_the_growth_prompt_names_the_failure_goal_and_later_reads(monkeypatch):
    prompts = planner(monkeypatch, json.dumps(WIDER))
    orch(recovery="grow").run("What colour is the jacket?", {"video": "v.mp4"}, plan=STOPS_AT_INSPECT)
    text = prompts[0][0]["content"]
    assert "WHAT FAILED" in text and "returned status 'not_found'" in text
    assert 'write the blackboard key "look"' in text and "- equals look.status ok" in text
    assert "Later steps read: look.answer" in text
    assert "nothing in 10-14s" in text                          # the failed result, as evidence
    assert '"jm"' in text or "- jm:" in text                    # the blackboard so far
    assert "NODE CONTRACTS" not in text
    assert "SEQUENCE: Runs children left-to-right" in text      # the built-in rules, reused


def test_the_answer_step_sees_the_new_output_attributed_to_its_node(monkeypatch):
    planner(monkeypatch, json.dumps(WIDER))
    result = orch(recovery="grow").run("q", {"video": "v.mp4"}, plan=STOPS_AT_INSPECT)
    leaves = ResponseSummarizer("m").extract_leaf_node_data(result.blackboard)
    inspects = [leaf for leaf in leaves if leaf["node_name"] == "inspect"]
    assert [leaf["status"] for leaf in inspects] == ["failure", "success"]
    assert inspects[0]["outputs"]["look"]["status"] == "not_found"
    assert inspects[1]["outputs"]["look"]["status"] == "ok"


def test_a_failed_condition_grows_a_subtree_that_establishes_it(monkeypatch):
    tree = {"type": "SEQUENCE", "children": [
        {"type": "CONDITION", "cond": {"op": "exists", "key": "transcript"}},
        {"type": "ACTION", "tool": "summarize", "params": {"transcript": "transcript"},
         "output_key": "summary"}]}
    planner(monkeypatch, json.dumps({"type": "ACTION", "tool": "transcribe",
                                     "params": {"video": "video"}, "output_key": "transcript"}))
    result = orch(recovery="grow").run("Summarize the speech", {"video": "v.mp4"}, plan=tree)
    assert result.status == "success"
    (rec,) = result.recoveries
    assert rec["trigger"] == "condition" and rec["key"] == "transcript"
    assert result.blackboard.get("summary") == "summary of hello there"


def test_an_action_that_raised_grows_with_the_goal_of_writing_its_key(monkeypatch):
    tree = {"type": "SEQUENCE", "children": [
        {"type": "ACTION", "tool": "flaky", "params": {"query": "a"}, "output_key": "f"}]}
    planner(monkeypatch, json.dumps({"type": "ACTION", "tool": "flaky", "params": {"query": "b"},
                                     "output_key": "f"}))
    result = orch(recovery="grow").run("q", {}, plan=tree)
    (rec,) = result.recoveries
    assert rec["trigger"] == "error" and rec["goal"] == ["exists f"]
    assert rec["outcome"] == "recovered"


def test_a_subtree_that_does_not_write_the_key_is_sent_back_for_repair(monkeypatch):
    bad = {**WIDER, "output_key": "elsewhere"}
    prompts = planner(monkeypatch, json.dumps(bad), json.dumps(WIDER))
    result = orch(recovery="grow").run("q", {"video": "v.mp4"}, plan=STOPS_AT_INSPECT)
    assert result.status == "success"
    assert 'must write "look" on every path' in prompts[1][-1]["content"]
    assert len(result.recoveries[0]["attempts"]) == 2


def test_the_validator_rejects_repeats_reused_keys_and_wrong_shapes(monkeypatch):
    repeat = STOPS_AT_INSPECT["children"][1]
    reused = {"type": "SEQUENCE", "children": [
        {"type": "ACTION", "tool": "locate", "params": {"query": "red jacket"}, "output_key": "jm"},
        WIDER]}
    wrong_shape = {"type": "ACTION", "tool": "caption", "params": {"video": "video"},
                   "output_key": "look"}
    prompts = planner(monkeypatch, json.dumps(repeat), json.dumps(reused), json.dumps(wrong_shape))
    result = orch(recovery="grow").run("q", {"video": "v.mp4"}, plan=STOPS_AT_INSPECT)
    feedback = [p[-1]["content"] for p in prompts[1:]]
    assert "repeats the failed call" in feedback[0]
    assert 'output_key "jm" is already on the blackboard' in feedback[1]
    (rec,) = result.recoveries
    assert rec["outcome"] == "planner_failed"
    assert "later steps read 'look.answer', but caption returns str" in rec["error"]
    assert result.status == "failure"


def test_a_subtree_that_misses_the_goal_is_caught_by_the_library_check(monkeypatch):
    # The planner forgets the contract: inspect a window again (a different query).
    narrow_again = {"type": "ACTION", "tool": "inspect",
                    "params": {"query": "red jacket", "start": "jm.best.start", "end": "jm.best.end"},
                    "output_key": "look"}
    planner(monkeypatch, json.dumps(narrow_again))
    result = orch(recovery="grow").run("q", {"video": "v.mp4"}, plan=STOPS_AT_INSPECT)
    assert result.status == "failure"
    assert result.recoveries[0]["outcome"] == "still_failed"
    assert CALLS["count"] == 0


def test_growth_stops_at_the_budget(monkeypatch):
    still_bad = {"type": "ACTION", "tool": "inspect",
                 "params": {"query": "q{n}", "start": "jm.best.start", "end": "jm.best.end"},
                 "output_key": "look", "ensures": [{"op": "equals", "key": "$out.status",
                                                    "value": "ok"}]}
    replies = [json.dumps(still_bad).replace("{n}", str(i)) for i in range(5)]
    prompts = planner(monkeypatch, *replies)
    result = orch(recovery="grow", max_recoveries=2).run("q", {"video": "v.mp4"},
                                                          plan=STOPS_AT_INSPECT)
    assert len(result.recoveries) == 2 and len(prompts) == 2
    assert [r["outcome"] for r in result.recoveries] == ["still_failed", "still_failed"]
    assert CALLS["locate"] == 1


def test_a_planner_that_never_answers_with_json_is_recorded_not_raised(monkeypatch):
    planner(monkeypatch, "I cannot help with that.")
    result = orch(recovery="grow", max_retries=2).run("q", {"video": "v.mp4"}, plan=STOPS_AT_INSPECT)
    assert result.status == "failure"
    assert result.recoveries[0]["outcome"] == "planner_failed"
    assert json.loads(json.dumps(result.diagnostics()))["recoveries"][0]["trigger"] == "contract"


def test_node_contracts_add_the_section_to_the_growth_prompt(monkeypatch):
    prompts = planner(monkeypatch, json.dumps(WIDER))
    orch(recovery="grow", node_contracts=True).run("q", {"video": "v.mp4"}, plan=STOPS_AT_INSPECT)
    assert "NODE CONTRACTS" in prompts[0][0]["content"]


# ----------------------------------------------------------------- retry

def test_retry_runs_only_the_failed_action_again(monkeypatch):
    tree = {"type": "SEQUENCE", "children": [
        {"type": "ACTION", "tool": "locate", "params": {"query": "jacket"}, "output_key": "jm"},
        {"type": "ACTION", "tool": "flaky", "params": {"query": "a"}, "output_key": "f"}]}
    prompts = planner(monkeypatch, "unused")
    result = orch(recovery="retry").run("q", {}, plan=tree)
    assert result.status == "success" and prompts == []
    assert CALLS == Counter(locate=1, flaky=2)
    assert result.recoveries[0]["strategy"] == "retry"


def test_retry_skips_conditions_and_stops_when_no_action_failed(monkeypatch):
    tree = {"type": "SEQUENCE", "children": [
        {"type": "CONDITION", "cond": {"op": "exists", "key": "transcript"}}]}
    planner(monkeypatch, "unused")
    result = orch(recovery="retry").run("q", {}, plan=tree)
    assert result.status == "failure" and result.recoveries == []


# ---------------------------------------------------------------- replan

def test_replan_writes_a_new_tree_that_can_use_what_was_found(monkeypatch):
    new_tree = {"type": "SEQUENCE", "children": [
        WIDER, {"type": "ACTION", "tool": "count", "params": {"text": "look.answer"},
                "output_key": "n"}]}
    prompts = planner(monkeypatch, json.dumps(new_tree))
    result = orch(recovery="replan").run("What colour is the jacket?", {"video": "v.mp4"},
                                         plan=STOPS_AT_INSPECT)
    assert result.status == "success"
    assert CALLS == Counter(locate=1, inspect=2, count=1)
    text = prompts[0][0]["content"]
    assert "An earlier behavior tree for this task failed" in text
    assert "- jm: dict" in text                                  # found keys shown as inputs
    assert result.show_bt() == new_tree and result.initial_bt_json == STOPS_AT_INSPECT


# ----------------------------------------------------------------- helpers

def test_tree_to_json_round_trips_through_the_parser():
    parser = BTParser({t.name: t for t in TOOLS})
    tree = {"type": "SELECTOR", "children": [
        STOPS_AT_INSPECT,
        {"type": "PARALLEL", "success_policy": "ANY", "failure_policy": "ALL",
         "children": [WIDER, {"type": "CONDITION", "cond": {"op": "exists", "key": "look"}}]}]}
    assert tree_to_json(parser.parse(tree)) == tree


def test_later_reads_and_certainly_writes():
    assert later_reads(STOPS_AT_INSPECT, "jm") == ["jm.best.start", "jm.best.end"]
    assert later_reads(STOPS_AT_INSPECT, "look") == ["look.answer"]
    assert later_reads({"type": "ACTION", "tool": "t", "params": {"q": "about {look.answer} now",
                                                               "x": {"$literal": "look.status"}}},
                       "look") == ["look.answer"]
    sel = {"type": "SELECTOR", "children": [WIDER, {**WIDER, "output_key": "other"}]}
    assert certainly_writes(WIDER, "look") and not certainly_writes(sel, "look")
    assert certainly_writes({"type": "SEQUENCE", "children": [
        {"type": "CONDITION", "cond": {"op": "exists", "key": "x"}}, WIDER]}, "look")


def test_unknown_strategies_are_rejected():
    with pytest.raises(ValueError, match="recovery must be one of"):
        orch(recovery="pray")


def test_remembered_nodes_do_not_log_again():
    parser = BTParser({t.name: t for t in TOOLS})
    root = parser.parse(STOPS_AT_INSPECT)
    from orchestree.runtime.recovery import remember_all
    remember_all(root)
    bb = Blackboard()
    root.tick(bb)
    n = len(bb.get_trace())
    root.tick(bb)
    assert CALLS["locate"] == 1 and len(bb.get_trace()) == n + 1   # only the SEQUENCE logs again

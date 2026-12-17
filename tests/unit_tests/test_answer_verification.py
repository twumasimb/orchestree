"""Answer verification: the answer step cites its evidence and a program checks the citations.

The fixtures follow failures seen in ViBOT runs: an answer that states text no
tool reported (mfS9bBj6IcQ), an answer resting on an insufficient_evidence
result (tBdwetBS1DA), and evidence in two frames of reference (2SdMmx_sLNc).
"""
import json
from types import SimpleNamespace

import pytest

from orchestree import Orchestrator, replay_blackboard, tool
from orchestree.blackboard import Blackboard
from orchestree.nodes.action import ActionNode
from orchestree.runtime.answer_check import (
    CITATION_INSTRUCTIONS,
    quote_in,
    safe_eval,
    split_answer,
    verify_answer,
)
from orchestree.runtime.summarizer import ResponseSummarizer

TASK = "What brand is printed on the jacket? Options: 0 NIKE, 1 REGATTA, 2 PUMA. Count 14 people."


@tool(description="Reads text in a window", returns={"status": "ok | insufficient_evidence",
                                                     "answer?": "str", "observations": ["str"]},
      failure_statuses=["insufficient_evidence"])
def read_text(query: str, status: str = "ok", text: str = "REGATTA GREAT OUTDOORS") -> dict:
    if status != "ok":
        return {"status": status, "observations": ["the logo is blurred"]}
    return {"status": "ok", "answer": text, "observations": [f"jacket reads {text}",
                                                             "about 28 people visible"]}


def run_tree(*nodes):
    bb = Blackboard()
    bb.set("question", TASK, source="user_input")
    for node in nodes:
        node.tick(bb)
    return bb


def block(**fields):
    body = {"answer": "1", "status": "answered", "citations": [], "computations": [],
            "conflicts": [], **fields}
    return f"```json\n{json.dumps(body)}\n```\nThe jacket says REGATTA.\nFinal Answer: (1)"


def reasons(report):
    return " | ".join(report.unresolved_reasons)


# ----------------------------------------------------------------- parsing

def test_the_block_is_split_from_the_answer():
    parsed, rest, error = split_answer(block(citations=[{"key": "jacket", "quote": "REGATTA"}]))
    assert error is None and parsed["answer"] == "1"
    assert rest == "The jacket says REGATTA.\nFinal Answer: (1)"


def test_a_bare_block_without_a_fence_is_found():
    parsed, rest, _ = split_answer('{"answer": "1", "citations": []}\nFinal Answer: (1)')
    assert parsed["citations"] == [] and rest == "Final Answer: (1)"


def test_a_malformed_block_is_unresolved_not_an_exception():
    bb = run_tree(ActionNode(read_text, {"query": "logo"}, output_key="jacket"))
    text, report = verify_answer(TASK, '```json\n{"citations": [oops]}\n```\nFinal Answer: (1)', bb)
    assert report.answer_status == "unresolved"
    assert "not valid JSON" in reasons(report)
    assert text == "Final Answer: (1)"
    text, report = verify_answer(TASK, "Final Answer: (1)", bb)
    assert report.answer_status == "unresolved" and "citations missing" in reasons(report)


# ------------------------------------------------------------------ checks

def test_a_grounded_answer_is_verified():
    bb = run_tree(ActionNode(read_text, {"query": "logo"}, output_key="jacket"))
    text, report = verify_answer(TASK, block(citations=[
        {"key": "jacket", "quote": "regatta  great outdoors"},
        {"key": "jacket.observations", "quote": "28"}],
        computations=[{"expr": "14 * 2", "value": 28}]), bb)
    assert report.answer_status == "verified", reasons(report)
    assert text.endswith("Final Answer: (1)")
    assert report.claimed_answer == "1"
    assert all(r.kind == "answer" for r in report.results)


def test_invented_text_fails_the_quote_check():
    # mfS9bBj6IcQ: the answer named text that no tool output contained.
    bb = run_tree(ActionNode(read_text, {"query": "logo"}, output_key="jacket"))
    _, report = verify_answer(TASK, block(citations=[{"key": "jacket", "quote": "PUMA"}]), bb)
    assert report.answer_status == "unresolved"
    assert "quote 'PUMA' does not appear in 'jacket'" in reasons(report)


def test_an_answer_resting_on_insufficient_evidence_is_unresolved():
    # tBdwetBS1DA: the only evidence came back insufficient_evidence.
    bb = run_tree(ActionNode(read_text, {"query": "logo", "status": "insufficient_evidence"},
                             output_key="jacket"))
    _, report = verify_answer(TASK, block(citations=[{"key": "jacket", "quote": "blurred"}]), bb)
    assert report.answer_status == "unresolved"
    assert "whose step read_text failed" in reasons(report)
    assert "insufficient_evidence" in reasons(report)


def test_citing_only_inputs_is_not_evidence():
    bb = run_tree(ActionNode(read_text, {"query": "logo"}, output_key="jacket"))
    _, report = verify_answer(TASK, block(citations=[{"key": "question", "quote": "REGATTA"}]), bb)
    assert report.answer_status == "unresolved"
    assert "no tool output is cited" in reasons(report)


def test_a_key_that_does_not_exist_is_unresolved():
    bb = run_tree(ActionNode(read_text, {"query": "logo"}, output_key="jacket"))
    _, report = verify_answer(TASK, block(citations=[{"key": "logo_text", "quote": "x"}]), bb)
    assert "cites 'logo_text', which is not on the blackboard" in reasons(report)


def test_reported_conflicts_and_a_self_marked_answer_are_unresolved():
    # 2SdMmx_sLNc: "his right (the viewer's left)"; the answer step can say so.
    bb = run_tree(ActionNode(read_text, {"query": "direction", "text": "his right (the viewer's left)"},
                             output_key="look"))
    cite = [{"key": "look", "quote": "his right"}]
    _, report = verify_answer(TASK, block(citations=cite,
                                          conflicts=["his right is the viewer's left"]), bb)
    assert "conflicting evidence" in reasons(report)
    _, report = verify_answer(TASK, block(citations=cite, status="unresolved"), bb)
    assert "marked the answer unresolved" in reasons(report)


def test_computations_are_recomputed_from_cited_numbers():
    bb = run_tree(ActionNode(read_text, {"query": "count"}, output_key="jacket"))
    cite = [{"key": "jacket.observations", "quote": "about 28 people"}]
    _, wrong = verify_answer(TASK, block(citations=cite,
                                         computations=[{"expr": "14 * 2", "value": 30}]), bb)
    assert "gives 28, not 30" in reasons(wrong)
    _, unknown = verify_answer(TASK, block(citations=cite,
                                           computations=[{"expr": "28 + 5", "value": 33}]), bb)
    assert "uses 5, found in no cited output or the task" in reasons(unknown)
    _, unsafe = verify_answer(TASK, block(citations=cite,
                                          computations=[{"expr": "__import__('os')", "value": 1}]), bb)
    assert "cannot be checked" in reasons(unsafe)


def test_caller_verifiers_run_last_and_can_fail_the_answer():
    def option_text_is_cited(task, answer, citations, blackboard):
        options = {"0": "NIKE", "1": "REGATTA", "2": "PUMA"}
        if not any(quote_in(options[answer], c.get("quote", "")) for c in citations):
            return f"option {answer} ({options[answer]}) appears in no cited quote"
        return None

    def broken(task, answer, citations, blackboard):
        raise RuntimeError("boom")

    bb = run_tree(ActionNode(read_text, {"query": "logo"}, output_key="jacket"))
    good = block(citations=[{"key": "jacket", "quote": "REGATTA"}])
    _, report = verify_answer(TASK, good, bb, [option_text_is_cited])
    assert report.answer_status == "verified"
    assert report.results[-1].source == "caller"
    _, report = verify_answer(TASK, block(answer="0", citations=[{"key": "jacket", "quote": "REGATTA"}]),
                              bb, [option_text_is_cited, broken])
    assert "option 0 (NIKE) appears in no cited quote" in reasons(report)
    assert "verifier broken raised RuntimeError: boom" in reasons(report)


@pytest.mark.parametrize(("quote", "value", "expected"), [
    ("Regatta", {"a": "REGATTA jacket"}, True),
    ("1,200", "about 1200 m", True),
    (28, ["28 people"], True),
    ("28.0", {"n": 28}, True),
    ("PUMA", {"a": "REGATTA"}, False),
    ("", "anything", False),
    ("'answer': '2'", {"status": "ok", "answer": "2"}, True),   # copied from the printed dict
    ("'answer': '3'", {"status": "ok", "answer": "2"}, False),
])
def test_quote_matching(quote, value, expected):
    assert quote_in(quote, value) is expected


def test_keys_copied_with_their_node_label_name_the_key():
    from orchestree.runtime.answer_check import citation_key
    assert citation_key("inspect_interval \u2192 train_inspection") == "train_inspection"
    assert citation_key("read_text -> jacket") == "jacket"
    assert citation_key("`jacket.observations`") == "jacket.observations"
    bb = run_tree(ActionNode(read_text, {"query": "logo"}, output_key="jacket"))
    _, report = verify_answer(TASK, block(citations=[{"key": "read_text \u2192 jacket",
                                                      "quote": "REGATTA"}]), bb)
    assert report.answer_status == "verified", reasons(report)


@pytest.mark.parametrize(("computed", "stated", "expected"), [
    (5 / 6, 0.8333, True), (5 / 6, 0.83, True), (5 / 6, "0.833", True), (500 / 6, 83.33, True),
    (500 / 6, 83, True), (5 / 6, 0.84, False), (0.6, 1, False), (5 / 6, 0.8, False),
    (28.0, 28, True), (28.0, 30, False), (5 / 6, "about 0.83", False),
])
def test_stated_values_may_be_rounded_to_their_digits(computed, stated, expected):
    from orchestree.runtime.answer_check import matches_stated
    assert matches_stated(computed, stated) is expected


def test_unit_constants_need_no_citation():
    bb = run_tree(ActionNode(read_text, {"query": "count"}, output_key="jacket"))
    cite = [{"key": "jacket.observations", "quote": "about 28 people"}]
    _, report = verify_answer(TASK, block(citations=cite, computations=[
        {"expr": "(28 / 14) * 100", "value": 200}]), bb)
    assert report.answer_status == "verified", reasons(report)


def test_safe_eval_allows_arithmetic_only():
    assert safe_eval("(14 + 2) * 3 / 4") == (12.0, [14.0, 2.0, 3.0, 4.0])
    for bad in ("2 ** 10", "abs(3)", "x + 1", "1 / 0"):
        with pytest.raises(ValueError):
            safe_eval(bad)


# ------------------------------------------------------------- summarizer

def test_the_prompt_asks_for_citations_and_drops_commit_when_verifying():
    bb = run_tree(ActionNode(read_text, {"query": "logo"}, output_key="jacket"))
    fmt = 'End with "Final Answer: (X)"'
    plain = ResponseSummarizer("m", answer_instructions=fmt)
    leaf = plain.extract_leaf_node_data(bb)
    assert "commit to the best-supported answer" in plain.build_summarization_prompt(TASK, leaf, "success")
    verifying = ResponseSummarizer("m", answer_instructions=fmt, verify_answers=True)
    prompt = verifying.build_summarization_prompt(TASK, leaf, "success")
    assert "commit to the best-supported answer" not in prompt
    assert CITATION_INSTRUCTIONS in prompt
    assert prompt.index(CITATION_INSTRUCTIONS) < prompt.index(fmt)
    # The system message still carries the format.
    assert fmt in verifying.build_messages(TASK, leaf, "success")[0]["content"]


# ------------------------------------------------------- orchestrator and replay

def reply(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


PLAN = {"type": "ACTION", "tool": "read_text", "params": {"query": "logo"}, "output_key": "jacket"}


def test_run_with_verify_answers_reports_verified_and_strips_the_block(monkeypatch):
    monkeypatch.setattr("orchestree.runtime.summarizer.completion",
                        lambda **kw: reply(block(citations=[{"key": "jacket", "quote": "REGATTA"}])))
    orch = Orchestrator(model="m", tools=[read_text], verify_answers=True)
    result = orch.run(TASK, {"question": TASK}, plan=PLAN)
    assert result.answer_status == "verified"
    assert "```" not in result.answer and result.answer.endswith("Final Answer: (1)")
    kinds = {r.kind for r in result.verification.results}
    assert kinds == {"status", "answer"}
    assert json.loads(json.dumps(result.diagnostics()))["verification"]["answer_status"] == "verified"


def test_run_without_verification_is_unchanged(monkeypatch):
    monkeypatch.setattr("orchestree.runtime.summarizer.completion", lambda **kw: reply("REGATTA"))
    result = Orchestrator(model="m", tools=[read_text]).run(TASK, {}, plan=PLAN)
    assert result.answer == "REGATTA" and result.answer_status is None


def test_a_failed_summary_call_is_unresolved(monkeypatch):
    def fail(**kw):
        raise ConnectionError("network down")
    monkeypatch.setattr("orchestree.runtime.summarizer.completion", fail)
    result = Orchestrator(model="m", tools=[read_text], verify_answers=True).run(TASK, {}, plan=PLAN)
    assert result.answer_status == "unresolved"
    assert "no answer to verify" in result.verification.unresolved_reasons[0]


def test_answer_verifiers_turn_verification_on():
    orch = Orchestrator(model="m", tools=[read_text], answer_verifiers=[lambda *a: None])
    assert orch.verify_answers and orch.summarizer.verify_answers


def test_replay_rebuilds_a_blackboard_the_answer_step_reads_like_the_live_one(monkeypatch):
    monkeypatch.setattr("orchestree.runtime.summarizer.completion", lambda **kw: reply("REGATTA"))
    live = Orchestrator(model="m", tools=[read_text]).run(TASK, {"question": TASK}, plan={
        "type": "SELECTOR", "children": [
            {"type": "ACTION", "tool": "read_text",
             "params": {"query": "logo", "status": "insufficient_evidence"}, "output_key": "first"},
            {"type": "ACTION", "tool": "read_text", "params": {"query": "logo"},
             "output_key": "second"}]})
    record = json.loads(json.dumps({"blackboard": live.show_blackboard(),
                                    "trace": live.diagnostics()["trace"]}))
    bb = replay_blackboard(record["blackboard"], record["trace"])
    summarizer = ResponseSummarizer("m")
    assert summarizer.extract_leaf_node_data(bb) == [
        {**leaf, "duration": pytest.approx(leaf["duration"], abs=1e-3)}
        for leaf in summarizer.extract_leaf_node_data(live.blackboard)]
    assert [h["source"] for h in bb.get_history()] == ["user_input", "read_text", "read_text"]

    monkeypatch.setattr("orchestree.runtime.summarizer.completion",
                        lambda **kw: reply(block(citations=[{"key": "second", "quote": "REGATTA"}])))
    again = Orchestrator(model="m", tools=[read_text], verify_answers=True).answer(TASK, bb, "success")
    assert again.answer_status == "verified" and again.phase == "answer"
    monkeypatch.setattr("orchestree.runtime.summarizer.completion",
                        lambda **kw: reply(block(citations=[{"key": "first", "quote": "blurred"}])))
    again = Orchestrator(model="m", tools=[read_text], verify_answers=True).answer(TASK, bb, "success")
    assert again.answer_status == "unresolved"


def test_replay_writes_an_errors_message_for_a_crashed_node():
    trace = [{"node": "read_text", "type": "ActionNode", "status": "failure", "duration": 0.1,
              "details": {"tool": "read_text", "output_key": "x", "error": "boom",
                          "error_type": "RuntimeError"}}]
    bb = replay_blackboard({"q": 1}, trace)
    assert bb.get("error") == "boom" and bb.get("q") == 1
    leaf = ResponseSummarizer("m").extract_leaf_node_data(bb)[0]
    assert leaf["outputs"] == {"error": "boom"}

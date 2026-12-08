"""Output schemas, the unified path resolver, plan validation, exemplars,
answer instructions and execution diagnostics."""
import json
from types import SimpleNamespace

import pytest

from orchestree import Exemplar, Orchestrator, PlanValidator, tool
from orchestree.blackboard import Blackboard, resolve_path, split_path
from orchestree.nodes.condition_evaluator import get_evaluator
from orchestree.planning.composer import BTComposer
from orchestree.runtime.summarizer import ResponseSummarizer
from orchestree.schema import format_returns, reference_fits


@tool(description="CLIP-ranked candidate windows",
      returns={"status": "ok | not_found",
               "candidates": [{"timestamp": "float seconds", "score": "float"}],
               "verdict?": "str"})
def search_video(video_path: str, query: str, max_frames: int = 64) -> dict:
    return {"status": "ok", "candidates": [{"timestamp": 3.0, "score": 0.9},
                                            {"timestamp": 7.5, "score": 0.4}]}


@tool(description="Inspect one timestamp", returns={"status": "str", "observations": "str"})
def inspect_frames(video_path: str, timestamps: list, query: str) -> dict:
    return {"status": "ok", "observations": f"seen at {timestamps}"}


@tool(description="Plain value", returns="str (file path)")
def extract_audio(video_path: str) -> str:
    return "/tmp/a.wav"


@tool(description="Unknown schema")
def legacy(x: str) -> dict:
    return {}


TOOLS = {t.name: t for t in (search_video, inspect_frames, extract_audio, legacy)}


def action(name, params, out):
    return {"type": "ACTION", "tool": name, "params": params, "output_key": out}


def reply(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


# --------------------------------------------------------------- 4.1 schemas

def test_tool_returns_defaults_to_none_and_is_stored():
    assert legacy.returns is None
    assert extract_audio.returns == "str (file path)"


def test_format_returns_is_compact():
    assert format_returns(search_video.returns) == \
        "{status, candidates: [{timestamp, score}], verdict?}"
    assert format_returns("float") == "float"


def test_composer_prints_returns_and_keeps_legacy_lines():
    prompt = BTComposer("m")._build_prompt("t", TOOLS)
    assert ("- search_video(video_path: str, query: str, max_frames: int = 64) -> "
            "{status, candidates: [{timestamp, score}], verdict?}: CLIP-ranked candidate windows") in prompt
    assert "- legacy(x: str) -> dict: Unknown schema" in prompt


@pytest.mark.parametrize("path,ok", [
    ("r.candidates.0.timestamp", True), ("r.candidates[-1].score", True),
    ("r.candidates.length", True), ("r.verdict", True), ("r.results.0", False),
    ("r.candidates.first", False), ("r.status.length", True), ("r.status.x", False)])
def test_reference_fits_schema(path, ok):
    assert reference_fits(search_video.returns, path)[0] is ok


def test_unknown_schema_skips_checks():
    assert reference_fits(None, "r.anything.at.all") == (True, None)


# --------------------------------------------------------------- resolver

def test_split_path_forms():
    assert split_path("a.b.0") == ["a", "b", "0"]
    assert split_path("a[0].b[-1]") == ["a", 0, "b", -1]
    with pytest.raises(ValueError):
        split_path("a..b")


def test_one_resolver_for_get_action_and_condition():
    bb = Blackboard()
    bb.set("r", {"candidates": [{"t": 1}, {"t": 2}], "0": "zero"})
    bb.set("dotted.key", 5)
    assert bb.get("r.candidates[-1].t") == 2
    assert bb.get("r.candidates.-1.t") == 2
    assert bb.get("r.candidates.length") == 2
    assert bb.get("r.0") == "zero"
    assert bb.get("dotted.key") == 5              # exact keys win
    with pytest.raises(KeyError):
        bb.get("r.candidates.5")
    evaluator = get_evaluator()
    assert evaluator.evaluate(bb, {"op": "gt", "key": "r.candidates.length", "value": 1})
    assert evaluator.evaluate(bb, {"op": "equals", "key": "r.candidates[0].t", "value": 1})
    from orchestree.nodes.action import ActionNode
    node = ActionNode(inspect_frames, {"timestamps": ["r.candidates[-1].t"], "query": "q"})
    assert node._resolve_value(["r.candidates[-1].t"], bb) == [2]
    assert resolve_path({"a": [1, 2, 3]}, "a[1]") == 2


# --------------------------------------------------------------- 4.3 validation

def validator():
    return PlanValidator(TOOLS, initial_keys=["video_path"])


def test_valid_plan_passes():
    plan = {"type": "SEQUENCE", "children": [
        action("search_video", {"video_path": "video_path", "query": "dog"}, "hits"),
        {"type": "CONDITION", "cond": {"op": "equals", "key": "hits.status", "value": "ok"}},
        action("inspect_frames", {"video_path": "video_path",
                                  "timestamps": ["hits.candidates.0.timestamp"], "query": "dog?"}, "look")]}
    report = validator().validate(plan)
    assert report.ok, report.errors


def test_field_the_tool_does_not_emit_is_rejected():
    # The v4 failure: 230 plans guarded on search_video.results.
    plan = {"type": "SEQUENCE", "children": [
        action("search_video", {"video_path": "video_path", "query": "dog"}, "hits"),
        {"type": "CONDITION", "cond": {"op": "exists", "key": "hits.results"}}]}
    report = validator().validate(plan)
    assert not report.ok
    assert "no field 'results'" in report.errors[0] and "candidates" in report.errors[0]


def test_invented_tool_and_unknown_param_are_rejected():
    plan = {"type": "SEQUENCE", "children": [
        action("store_answer", {"answer": "2"}, "a"),
        action("search_video", {"video_path": "video_path", "query": "x", "fps": 2}, "h")]}
    errors = validator().validate(plan).errors
    assert any("unknown tool 'store_answer'" in e for e in errors)
    assert any("unknown parameter 'fps'" in e for e in errors)


def test_flow_errors_and_branch_warnings():
    later = {"type": "SEQUENCE", "children": [
        action("inspect_frames", {"video_path": "video_path", "timestamps": ["hits.candidates.0.timestamp"],
                                  "query": "q"}, "look"),
        action("search_video", {"video_path": "video_path", "query": "dog"}, "hits")]}
    assert any("produced later" in e for e in validator().validate(later).errors)
    branch = {"type": "SEQUENCE", "children": [
        {"type": "SELECTOR", "children": [
            action("search_video", {"video_path": "video_path", "query": "dog"}, "hits"),
            action("extract_audio", {"video_path": "video_path"}, "wav")]},
        action("inspect_frames", {"video_path": "video_path", "timestamps": ["hits.candidates.0.timestamp"],
                                  "query": "q"}, "look")]}
    report = validator().validate(branch)
    assert report.ok and any("may not run" in w for w in report.warnings)
    missing = {"type": "SEQUENCE", "children": [action("inspect_frames", {"query": "q"}, "look")]}
    assert any("'timestamps' is missing" in e for e in validator().validate(missing).errors)


@tool(description="Difference", returns="number")
def subtract(a: float, b: float) -> float:
    return a - b


@tool(description="Lookup that may find nothing", returns="str | None")
def lookup(name: str):
    return None


def guard_plan(producer: dict, op: str, key: str) -> dict:
    return {"type": "SEQUENCE", "children": [producer, {"type": "CONDITION",
                                                        "cond": {"op": op, "key": key}}]}


def test_guard_on_a_key_that_is_always_set_is_flagged():
    # The calculator planner wrote: subtract -> denominator, then exists denominator.
    v = PlanValidator({"subtract": subtract})
    sub = action("subtract", {"a": 5, "b": 5}, "denominator")
    exists = v.validate(guard_plan(sub, "exists", "denominator"))
    assert exists.ok
    assert any("always passes" in w and "denominator" in w for w in exists.warnings)
    not_exists = v.validate(guard_plan(sub, "not_exists", "denominator"))
    assert any("always fails" in w for w in not_exists.warnings)


def test_guard_on_an_input_key_is_not_flagged():
    # An input can be None, and a later step that writes the
    # same key has not run yet at the guard.
    v = PlanValidator(TOOLS, initial_keys=["video_path"])
    plan = {"type": "SEQUENCE", "children": [
        {"type": "CONDITION", "cond": {"op": "exists", "key": "video_path"}},
        action("extract_audio", {"video_path": "video_path"}, "video_path")]}
    assert not [w for w in v.validate(plan).warnings if "always" in w or "result object" in w]


def test_guard_that_can_fail_is_not_flagged():
    sub = action("subtract", {"a": 5, "b": 5}, "denominator")
    tools = {"subtract": subtract, "lookup": lookup, "legacy": legacy}

    def warned(plan):
        return [w for w in PlanValidator(tools).validate(plan).warnings if "always" in w]

    # The tool may return None, so exists can fail.
    assert warned(guard_plan(action("lookup", {"name": "x"}, "hit"), "exists", "hit")) == []
    # Unknown return schema: the tool may return None.
    assert warned(guard_plan(action("legacy", {"x": "y"}, "out"), "exists", "out")) == []
    # The key is only possible: the selector's first branch may not run.
    branch = {"type": "SEQUENCE", "children": [
        {"type": "SELECTOR", "children": [sub, action("lookup", {"name": "x"}, "hit")]},
        {"type": "CONDITION", "cond": {"op": "exists", "key": "denominator"}}]}
    assert warned(branch) == []

    # Another writer of the same key may leave it None.
    overwrite = {"type": "SEQUENCE", "children": [
        action("subtract", {"a": 5, "b": 5}, "hit"), action("lookup", {"name": "x"}, "hit"),
        {"type": "CONDITION", "cond": {"op": "exists", "key": "hit"}}]}
    assert warned(overwrite) == []
    arms = {"type": "SEQUENCE", "children": [
        {"type": "SELECTOR", "children": [action("subtract", {"a": 1, "b": 1}, "hit"),
                                          action("lookup", {"name": "x"}, "hit")]},
        {"type": "CONDITION", "cond": {"op": "exists", "key": "hit"}}]}
    assert warned(arms) == []


def test_result_object_guard_is_flagged_only_when_the_key_is_certain():
    # Before: flagged even when a SELECTOR branch that writes the key may not run.
    def warned(plan):
        return [w for w in validator().validate(plan).warnings if "result object" in w]

    search = action("search_video", {"video_path": "video_path", "query": "dog"}, "hits")
    guard = {"type": "CONDITION", "cond": {"op": "exists", "key": "hits"}}
    maybe = {"type": "SEQUENCE", "children": [
        {"type": "SELECTOR", "children": [search, action("extract_audio", {"video_path": "video_path"},
                                                         "wav")]}, guard]}
    assert warned(maybe) == []
    assert len(warned({"type": "SEQUENCE", "children": [search, guard]})) == 1


def test_extra_validators_run_after_builtin():
    def budget(bt, tools):
        return ["budget: too many frames"]
    plan = {"type": "SEQUENCE", "children": [
        action("search_video", {"video_path": "video_path", "query": "dog"}, "hits")]}
    report = PlanValidator(TOOLS, ["video_path"], extra=[budget, lambda bt, t: ([], ["w"])]).validate(plan)
    assert report.errors == ["budget: too many frames"] and report.warnings == ["w"]


def test_composer_repairs_with_validator_feedback(monkeypatch):
    bad = json.dumps({"type": "SEQUENCE", "children": [
        action("search_video", {"video_path": "video_path", "query": "dog"}, "hits"),
        {"type": "CONDITION", "cond": {"op": "exists", "key": "hits.results"}}]})
    good = json.dumps({"type": "SEQUENCE", "children": [
        action("search_video", {"video_path": "video_path", "query": "dog"}, "hits"),
        {"type": "CONDITION", "cond": {"op": "equals", "key": "hits.status", "value": "ok"}}]})
    sent = []
    replies = iter([reply(bad), reply(good)])

    def fake_completion(**kwargs):
        sent.append(kwargs["messages"])
        return next(replies)
    monkeypatch.setattr("orchestree.planning.composer.completion", fake_completion)
    composer = BTComposer("m", validator=validator())
    bt = composer.generate_bt("t", TOOLS, input_keys=["video_path"])
    assert bt["children"][1]["cond"]["key"] == "hits.status"
    assert composer.last_report.ok and len(composer.last_attempts) == 2
    assert "no field 'results'" in sent[1][-1]["content"] and sent[1][-2]["role"] == "assistant"


def test_repair_off_returns_first_tree_with_its_report(monkeypatch):
    bad = json.dumps({"type": "SEQUENCE", "children": [action("store_answer", {}, "a")]})
    monkeypatch.setattr("orchestree.planning.composer.completion", lambda **kw: reply(bad))
    composer = BTComposer("m", validator=validator(), repair=False)
    composer.generate_bt("t", TOOLS, input_keys=["video_path"])
    assert not composer.last_report.ok and len(composer.last_attempts) == 1


def test_reasoning_block_with_braces_is_skipped(monkeypatch):
    text = ("<reasoning>use {hits} then {x: 1}</reasoning>\n"
            + json.dumps({"type": "SEQUENCE", "children": [action("extract_audio", {}, "w")]}))
    monkeypatch.setattr("orchestree.planning.composer.completion", lambda **kw: reply(text))
    assert BTComposer("m").generate_bt("t", TOOLS)["type"] == "SEQUENCE"


# --------------------------------------------------------------- 4.2 exemplars

def pool():
    return {"arm": "metadata_free", "exemplars": [
        {"index": 0, "question": "What color?", "choices": ["a", "b", "c", "d", "e"],
         "reasoning": "search then look", "metadata": None,
         "tree": {"type": "SEQUENCE", "children": [action("extract_audio", {}, "w")]}}]}


def test_exemplar_from_pool(tmp_path):
    path = tmp_path / "pool.json"
    path.write_text(json.dumps(pool()))
    [e] = Exemplar.from_pool(path)
    assert e.task.startswith("Question: What color?\nChoices:\n  0: a") and e.index == 0


def test_exemplars_keep_the_construction_argument():
    default = BTComposer("m")._build_prompt("TASK", TOOLS, ["video_path"])
    with_pool = BTComposer("m", exemplars=Exemplar.from_pool(pool()))._build_prompt(
        "TASK", TOOLS, ["video_path"])
    claim = "A behavior tree is the data dependencies of this task"
    head = default.split("AVAILABLE TOOLS")[0]
    assert claim in head and "Example 1" not in head and "extract_audio" not in head
    assert claim in with_pool
    assert with_pool.index(claim) < with_pool.index("WORKED EXEMPLARS") < with_pool.index("AVAILABLE TOOLS")
    assert "WORKED EXEMPLARS\n\nEXEMPLAR 1\nQuestion: What color?" in with_pool
    assert with_pool.split("AVAILABLE TOOLS")[1] == default.split("AVAILABLE TOOLS")[1]


def test_system_prompt_assembly_order_and_sampler():
    two = Exemplar.from_pool(pool()) * 2
    composer = BTComposer("m", system_prompt="ROLE\n\n{tools}\n\nRULES", exemplars=two,
                          exemplar_sampler=lambda task, ex: ex[:1])
    prompt = composer._build_prompt("CURRENT", {"legacy": legacy})
    assert prompt.index("ROLE") < prompt.index("- legacy(") < prompt.index("RULES") \
        < prompt.index("WORKED EXEMPLARS") < prompt.index("CURRENT")
    assert prompt.count("EXEMPLAR ") == 1
    appended = BTComposer("m", system_prompt="S")._build_prompt("CURRENT", {"legacy": legacy})
    assert appended == "S\n\nAVAILABLE TOOLS\n- legacy(x: str) -> dict: Unknown schema\n\nCURRENT"


def test_orchestrator_accepts_pool_path(tmp_path):
    path = tmp_path / "pool.json"
    path.write_text(json.dumps(pool()))
    orch = Orchestrator(model="m", tools=list(TOOLS.values()), exemplars=str(path))
    assert orch.composer.exemplars[0].question == "What color?"


# --------------------------------------------------------------- answer instructions

def test_answer_instructions_change_the_summary_prompt():
    plain = ResponseSummarizer("m").build_summarization_prompt("Q", [], "failure")
    fmt = ResponseSummarizer("m", answer_instructions='End with "Final Answer: (X)".')
    prompt = fmt.build_summarization_prompt("Q", [], "failure")
    assert "explain what went wrong" in plain
    assert 'End with "Final Answer: (X)".' in prompt and "still answer" in prompt


CALC_FORMAT = ("State the final number first, then at most one short sentence. "
               "If a step failed, say which step and why, and give no number.")


def test_answer_instructions_win_where_they_conflict(monkeypatch):
    # The calculator's format says "give no number" after a failed step; the
    # prompt says "commit to the best-supported answer". The format must win
    # there, and the commit line must survive for formats that say nothing
    # about failure (benchmark formats rely on it).
    from orchestree.runtime.summarizer import SYSTEM_FORMAT_HEADER

    system, user = ResponseSummarizer("m", answer_instructions=CALC_FORMAT).build_messages(
        "Q", [], "failure")
    assert system == {"role": "system", "content": f"{SYSTEM_FORMAT_HEADER}\n{CALC_FORMAT}"}
    assert "conflicts" in SYSTEM_FORMAT_HEADER and "step failed" not in SYSTEM_FORMAT_HEADER
    # The user prompt is unchanged: the commit line stays, then the format.
    assert user == {"role": "user", "content": ResponseSummarizer(
        "m", answer_instructions=CALC_FORMAT).build_summarization_prompt("Q", [], "failure")}
    text = user["content"]
    assert text.index("commit to the best-supported answer") < text.index("Required answer format:")
    assert text.index("Required answer format:") < text.index(CALC_FORMAT)

    plain = ResponseSummarizer("m").build_messages("Q", [], "failure")
    assert [m["role"] for m in plain] == ["user"]
    assert "Required answer format" not in plain[0]["content"]

    sent = {}

    def fake_completion(**kw):
        sent.update(kw)
        return reply("Final Answer: (1)")

    monkeypatch.setattr("orchestree.runtime.summarizer.completion", fake_completion)
    ResponseSummarizer("m", answer_instructions=CALC_FORMAT).summarize("Q", Blackboard(), "failure")
    assert sent["messages"][0] == system and sent["messages"][1] == user


def test_a_failed_summary_call_still_returns_the_run(monkeypatch):
    # Some routes reject a leading system message, and the
    # exception used to escape run() after the tree had already executed.
    def rejected(**kw):
        raise RuntimeError("system role not supported")

    monkeypatch.setattr("orchestree.runtime.summarizer.completion", rejected)
    orch = Orchestrator(model="m", tools=[extract_audio], answer_instructions=CALC_FORMAT)
    result = orch.run(task="t", inputs={"video_path": "/v"},
                      plan=action("extract_audio", {"video_path": "video_path"}, "wav"))
    # The tree's own status stands; phase and error say the summary call failed,
    # so a caller can tell the fallback text from a real answer.
    assert result.status == "success" and result.phase == "summarization"
    assert result.error == "summary call failed: RuntimeError: system role not supported"
    assert "Summary unavailable (RuntimeError: system role not supported)" in result.answer
    assert "extract_audio -> wav: /tmp/a.wav" in result.answer
    events = [e.event_type for e in result.execution_log.events]
    assert "summarization_failed" in events
    assert result.blackboard.get("wav") == "/tmp/a.wav"
    # The next run on the same orchestrator starts clean.
    monkeypatch.setattr("orchestree.runtime.summarizer.completion", lambda **kw: reply("ok"))
    again = orch.run(task="t", inputs={"video_path": "/v"},
                     plan=action("extract_audio", {"video_path": "video_path"}, "wav"))
    assert again.phase == "execution" and again.error is None


# --------------------------------------------------------------- diagnostics and plan=

def test_fixed_plan_diagnostics(monkeypatch):
    orch = Orchestrator(model="m", tools=list(TOOLS.values()), validate=True,
                        answer_instructions="End with Final Answer: (X)")
    monkeypatch.setattr(orch.composer, "generate_bt", lambda *a, **k: pytest.fail("plan= bypasses it"))
    monkeypatch.setattr(orch.summarizer, "summarize", lambda **kw: "Final Answer: (1)")
    plan = {"type": "SEQUENCE", "children": [
        action("search_video", {"video_path": "video_path", "query": "dog"}, "hits"),
        {"type": "CONDITION", "cond": {"op": "exists", "key": "hits.results"}},
        action("extract_audio", {"video_path": "video_path"}, "wav")]}
    result = orch.run(task="t", inputs={"video_path": "/v.mp4"}, plan=plan)
    diag = result.diagnostics()
    assert result.status == "failure" and diag["phase"] == "execution"
    assert not diag["validation"]["ok"]
    first = diag["first_failure"]
    assert first["type"] == "ConditionNode"
    assert first["details"]["missing"] == "hits.results"
    assert first["details"]["available"] == ["candidates", "status"]
    assert "hits" in first["details"]["present_keys"]
    assert [t["node"] for t in diag["trace"]][:2] == ["search_video", "Condition"]
    json.dumps(diag)


def test_failing_action_reports_its_error(monkeypatch):
    @tool(description="boom")
    def boom(video_path: str) -> dict:
        raise RuntimeError("decoder missing")
    orch = Orchestrator(model="m", tools=[boom])
    monkeypatch.setattr(orch.summarizer, "summarize", lambda **kw: "x")
    result = orch.run(task="t", inputs={"video_path": "/v"}, plan={
        "type": "SEQUENCE", "children": [action("boom", {"video_path": "video_path"}, "b")]})
    assert result.first_failure["details"]["error"] == "decoder missing"
    assert result.failed_guards == []


def no_plan(*a, **k):
    raise ValueError("not a valid model ID")


def test_verbose_prints_why_planning_stopped(monkeypatch, capsys):
    orch = Orchestrator(model="m", tools=[extract_audio])
    monkeypatch.setattr(orch.composer, "generate_bt", no_plan)
    monkeypatch.setattr(orch.summarizer, "summarize_error", lambda **kw: "Sorry, planning failed.")
    result = orch.run(task="t", inputs={}, verbose=True)
    out = capsys.readouterr().out
    assert result.phase == "composition"
    assert "RUN STOPPED" in out and "Phase: composition" in out
    assert "not a valid model ID" in out and "Sorry, planning failed." in out


def test_verbose_prints_why_parsing_stopped(monkeypatch, capsys):
    orch = Orchestrator(model="m", tools=[extract_audio])
    monkeypatch.setattr(orch.summarizer, "summarize_error", lambda **kw: "Sorry, parsing failed.")
    result = orch.run(task="t", inputs={}, verbose=True,
                      plan=action("no_such_tool", {}, "x"))
    out = capsys.readouterr().out
    assert result.phase == "parsing"
    assert "RUN STOPPED" in out and "Phase: parsing" in out
    assert result.error and result.error in out and "Sorry, parsing failed." in out


def test_quiet_run_prints_nothing_when_planning_stops(monkeypatch, capsys):
    orch = Orchestrator(model="m", tools=[extract_audio])
    monkeypatch.setattr(orch.composer, "generate_bt", no_plan)
    monkeypatch.setattr(orch.summarizer, "summarize_error", lambda **kw: "s")
    orch.run(task="t", inputs={})
    assert capsys.readouterr().out == ""


def test_strict_paths_raise_naming_what_exists(monkeypatch):
    from orchestree.nodes.action import ActionNode
    bb = Blackboard()
    bb.set("hits", {"status": "ok", "candidates": [{"timestamp": 3.0}]})
    lax = ActionNode(inspect_frames, {})
    assert lax._resolve_value("hits.results.0", bb) == "hits.results.0"    # legacy fallback
    strict = ActionNode(inspect_frames, {}, strict_paths=True)
    with pytest.raises(KeyError, match="no 'hits.results'.*candidates"):
        strict._resolve_value("hits.results.0", bb)
    with pytest.raises(KeyError, match="list of length 1"):
        strict._resolve_value("look at {hits.candidates.5.timestamp}", bb)
    # Not a blackboard root: literal text, even in strict mode.
    assert strict._resolve_value("person.red car", bb) == "person.red car"
    assert strict._resolve_value("e.g", bb) == "e.g"
    orch = Orchestrator(model="m", tools=list(TOOLS.values()), strict_paths=True)
    monkeypatch.setattr(orch.summarizer, "summarize", lambda **kw: "x")
    result = orch.run(task="t", inputs={"video_path": "/v"}, plan={"type": "SEQUENCE", "children": [
        action("search_video", {"video_path": "video_path", "query": "dog"}, "hits"),
        action("inspect_frames", {"video_path": "video_path", "timestamps": ["hits.results.0"],
                                  "query": "q"}, "look")]})
    assert "no 'hits.results'" in result.first_failure["details"]["error"]


def test_summary_prompt_keeps_long_outputs_whole():
    # Tool outputs put `answer` after frames and timestamps; a cut hides it.
    value = {"frames": ["f"] * 2000, "answer": "the host shakes hands"}
    leaf = [{"node_name": "inspect", "status": "success", "duration": 0.0,
             "outputs": {"obs": value}}]
    prompt = ResponseSummarizer("m").build_summarization_prompt("Q", leaf, "success")
    assert str(value) in prompt


def test_pool_plan_is_shown_as_a_plan_block_and_stripped_from_replies():
    from orchestree.exemplars import Exemplar, render_exemplar
    pool = {"exemplars": [{"question": "Q?", "choices": ["a", "b"], "tree": {"type": "SEQUENCE"},
                           "plan": "1. Look.\n2. Hand it over.", "index": 0}]}
    (e,) = Exemplar.from_pool(pool)
    assert e.plan == "1. Look.\n2. Hand it over."
    assert "<plan>\n1. Look.\n2. Hand it over.\n</plan>" in render_exemplar(e, 1)

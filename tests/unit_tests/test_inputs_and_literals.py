"""Inputs, literals and previews: the bugs these tests keep fixed.

- a literal that equals a blackboard key was replaced by the key's value
- an unrelated key overrode a parameter's default (top_k(k=3) with key "k")
- a path into a key whose value is None went on as literal text
- the planner saw only input names, so it passed file paths to image tools
- 4,000 audio samples went into the summary prompt
"""
from types import SimpleNamespace

from orchestree import Orchestrator, PlanValidator, tool
from orchestree.blackboard import Blackboard
from orchestree.nodes.action import ActionNode
from orchestree.planning.composer import BTComposer
from orchestree.planning.inputs import holds_secret, looks_secret, preview
from orchestree.planning.validator import _accepted_names, _accepts
from orchestree.runtime.summarizer import ResponseSummarizer, compact_numbers
from orchestree.status import NodeStatus


@tool(description="Count a word")
def count_word(text: str, word: str) -> int:
    return text.lower().split().count(word.lower())


@tool(description="Top k values")
def top_k(values: list, k: int = 3) -> list:
    return sorted(values, reverse=True)[:k]


@tool(description="Find an order", returns="dict | None")
def lookup(order_id: str) -> dict | None:
    return None


@tool(description="Greet")
def greet(name: str) -> str:
    return f"Hello {name}"


@tool(description="Load a grayscale image", returns={"width": "int", "pixels": [["int"]]})
def load_image(path: str) -> dict:
    return {"width": 2, "pixels": [[0, 1], [2, 3]]}


@tool(description="Mean pixel value", returns="float")
def mean_brightness(image: dict) -> float:
    return 1.5


@tool(description="Anything goes")
def describe(thing) -> str:
    return str(thing)


TOOLS = {t.name: t for t in (count_word, top_k, lookup, greet, load_image, mean_brightness,
                             describe)}


def action(name, params, out):
    return {"type": "ACTION", "tool": name, "params": params, "output_key": out}


def seq(*children):
    return {"type": "SEQUENCE", "children": list(children)}


def reply(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


# --------------------------------------------------------------- {"$literal": ...}

def test_a_literal_is_passed_through_even_when_it_names_a_key():
    bb = Blackboard()
    bb.set("text", "refund the refund")
    bb.set("refund", 25.0)
    node = ActionNode(count_word, {"text": "text", "word": {"$literal": "refund"}}, "n")
    assert node.tick(bb) == NodeStatus.SUCCESS
    assert bb.get("n") == 2


def test_without_the_escape_a_key_name_still_resolves():
    # The default is unchanged: a string that is a key is that key's value.
    bb = Blackboard()
    bb.set("name", "Ada")
    node = ActionNode(greet, {"name": "name"}, "g")
    node.tick(bb)
    assert bb.get("g") == "Hello Ada"


def test_a_literal_inside_a_list_and_a_template_is_left_alone():
    bb = Blackboard()
    bb.set("x", 1)
    node = ActionNode(describe, {"thing": [{"$literal": "x"}, {"$literal": "{x}"}, "x"]}, "d")
    node.tick(bb)
    assert bb.get("d") == "['x', '{x}', 1]"


def test_a_one_key_literal_dict_is_passed_by_wrapping_it_twice():
    # {"$literal": x} meant as data is unwrapped; one more wrap keeps it.
    bb = Blackboard()
    node = ActionNode(describe, {"thing": {"$literal": {"$literal": "refund"}}}, "d")
    node.tick(bb)
    assert bb.get("d") == "{'$literal': 'refund'}"


def test_a_condition_value_can_be_escaped_too():
    from orchestree.nodes.condition_evaluator import get_evaluator
    bb = Blackboard()
    bb.set("word", "refund")
    cond = {"op": "equals", "key": "word", "value": {"$literal": "refund"}}
    assert get_evaluator().evaluate(bb, cond) is True


def test_the_validator_does_not_read_a_literal_as_a_key():
    tree = seq(action("count_word", {"text": {"$literal": "a b"},
                                     "word": {"$literal": "later_key"}}, "n"),
               action("greet", {"name": {"$literal": "x"}}, "later_key"))
    report = PlanValidator(TOOLS).validate(tree)
    assert report.ok, report.errors
    assert not any("later_key" in w for w in report.warnings)


# --------------------------------------------------------------- defaults stay defaults

def test_a_parameter_with_a_default_is_not_auto_filled():
    bb = Blackboard()
    bb.set("values", [5, 1, 4, 2, 3])
    bb.set("k", 99)   # unrelated input that happens to be called k
    node = ActionNode(top_k, {"values": "values"}, "top")
    node.tick(bb)
    assert bb.get("top") == [5, 4, 3]


def test_a_required_parameter_is_still_auto_filled():
    bb = Blackboard()
    bb.set("name", "Ada")
    node = ActionNode(greet, {}, "g")
    node.tick(bb)
    assert bb.get("g") == "Hello Ada"


# --------------------------------------------------------------- path into None

def test_a_path_into_a_none_result_fails_the_node():
    bb = Blackboard()
    bb.set("order", None)
    node = ActionNode(greet, {"name": "order.customer"}, "g")
    assert node.tick(bb) == NodeStatus.FAILURE
    assert "'order' is None" in bb.get("error")
    assert not bb.has("g")


def test_a_bracket_path_into_none_fails_and_says_how_to_pass_text():
    bb = Blackboard()
    bb.set("order", None)
    node = ActionNode(greet, {"name": "order[0]"}, "g")
    assert node.tick(bb) == NodeStatus.FAILURE
    assert '{"$literal": "order[0]"}' in bb.get("error")


def test_text_with_dots_is_still_a_literal():
    bb = Blackboard()
    bb.set("order", {"customer": "Ada"})
    node = ActionNode(greet, {"name": "e.g. Bob"}, "g")
    node.tick(bb)
    assert bb.get("g") == "Hello e.g. Bob"


# --------------------------------------------------------------- input types

def test_an_input_of_the_wrong_type_for_a_parameter_is_an_error():
    tree = action("mean_brightness", {"image": "part_a"}, "mean")
    report = PlanValidator(TOOLS).validate(tree, inputs={"part_a": "data/part_a.pgm"})
    assert not report.ok
    [error] = report.errors
    assert "'image' names the input 'part_a', which holds a str ('data/part_a.pgm')" in error
    assert "mean_brightness takes dict" in error
    assert '{"$literal": "part_a"}' in error


def test_an_input_of_the_right_type_passes():
    tree = action("mean_brightness", {"image": "img"}, "mean")
    assert PlanValidator(TOOLS).validate(tree, inputs={"img": {"width": 1}}).ok


def test_an_input_overwritten_by_an_earlier_step_is_not_checked():
    # load_image writes "part_a", so the later read is the image, not the path.
    tree = seq(action("load_image", {"path": "part_a"}, "part_a"),
               action("mean_brightness", {"image": "part_a"}, "mean"))
    report = PlanValidator(TOOLS).validate(tree, inputs={"part_a": "data/part_a.pgm"})
    assert report.ok, report.errors


def test_an_unannotated_or_union_parameter_is_not_checked():
    validator = PlanValidator(TOOLS)
    assert validator.validate(action("describe", {"thing": "v"}, "d"), inputs={"v": 3}).ok
    # An int input where a float is wanted is fine; a float where int is wanted is not.
    @tool(description="Scale")
    def scale(x: float, times: int) -> float:
        return x * times
    tools = {**TOOLS, "scale": scale}
    ok = PlanValidator(tools).validate(action("scale", {"x": "a", "times": "b"}, "s"),
                                       inputs={"a": 2, "b": 3})
    bad = PlanValidator(tools).validate(action("scale", {"x": "a", "times": "b"}, "s"),
                                        inputs={"a": 2, "b": 2.5})
    assert ok.ok and not bad.ok


def test_string_annotations_are_checked_too():
    # Example files use `from __future__ import annotations`, so annotations are text.
    def handler(image: "dict") -> float:
        return 0.0
    stringly = tool(description="d")(handler)
    report = PlanValidator({"stringly": stringly}).validate(
        action("stringly", {"image": "p"}, "o"), inputs={"p": "x.pgm"})
    assert not report.ok


def test_a_parameter_left_to_auto_fill_from_an_input_is_checked():
    # The input is called image, so mean_brightness(image)
    # auto-fills the path without naming it in params.
    report = PlanValidator(TOOLS).validate(action("mean_brightness", {}, "mean"),
                                           inputs={"image": "a.pgm"})
    assert not report.ok
    assert "'image' auto-fills from the input 'image', which holds a str" in report.errors[0]


def test_optional_and_nested_annotations_are_read():
    def accepts(annotation, value):
        names = _accepted_names(annotation)
        return None if names is None else _accepts(names, value)

    assert accepts("Optional[dict]", "a.pgm") is False
    assert accepts("Optional[dict]", None) is True
    assert accepts("typing.Optional[dict]", {}) is True
    assert accepts("dict[str, int | None] | None", "x") is False
    assert accepts("Union[dict, list]", [1]) is True
    assert accepts("Union[dict, Image]", "x") is None       # a class: not checked
    assert accepts('Literal["png", "jpg"]', "gif") is None  # not checked
    assert accepts("typing.List[str]", "abc") is False


def test_bool_is_not_a_number_but_numeric_abcs_are():
    from decimal import Decimal
    from fractions import Fraction
    names = _accepted_names("int")
    assert not _accepts(names, True)
    assert _accepts(_accepted_names("float"), Fraction(1, 2))
    assert not _accepts(_accepted_names("float"), Decimal("1.5"))  # Decimal is not Real
    assert _accepts(_accepted_names("bool"), True)


def test_a_credential_input_is_not_shown_in_a_type_error():
    @tool(description="d")
    def use(config: dict) -> str:
        return ""
    report = PlanValidator({"use": use}).validate(action("use", {"config": "api_token"}, "o"),
                                                  inputs={"api_token": "sk-123"})
    assert not report.ok and "sk-123" not in report.errors[0] and "(hidden)" in report.errors[0]


def test_without_input_values_nothing_changes():
    tree = action("mean_brightness", {"image": "part_a"}, "mean")
    assert PlanValidator(TOOLS).validate(tree, initial_keys=["part_a"]).ok


# --------------------------------------------------------------- input previews

def test_the_planner_sees_each_input_type_and_a_preview():
    block = BTComposer.format_inputs(["part_a", "rows", "refund"],
                                     {"part_a": "data/part_a.pgm", "rows": [1, 2, 3],
                                      "refund": 25.0}, 80)
    assert "- part_a: str = 'data/part_a.pgm'" in block
    assert "- rows: list, 3 items = [1, 2, 3]" in block
    assert "- refund: float = 25.0" in block
    assert '{"$literal": "name"}' in block


def test_a_long_preview_is_cut_and_a_secret_is_hidden():
    block = BTComposer.format_inputs(["doc", "api_key"],
                                     {"doc": "x" * 500, "api_key": "sk-123"}, 20)
    line = next(line for line in block.splitlines() if line.startswith("- doc"))
    assert line.endswith("...") and len(line) < 50
    assert "- api_key: str (value hidden)" in block
    assert "sk-123" not in block


def test_credentials_are_found_by_word_and_inside_dicts():
    assert looks_secret("private_key") and looks_secret("Authorization")
    assert looks_secret("pwd") and looks_secret("api_token") and looks_secret("access_token")
    assert looks_secret("client_secret") and looks_secret("session_id")
    # These name ordinary data and must stay visible.
    for plain in ("tokenizer", "region", "token_id", "token_count", "auth", "session"):
        assert not looks_secret(plain), plain
    assert not holds_secret([{"token_id": "sent_42", "text": "hello"}])
    block = BTComposer.format_inputs(["config", "doc"],
                                     {"config": {"db": {"password": "hunter2"}}, "doc": "ok"}, 80)
    assert "hunter2" not in block and "- config: dict, 1 items (value hidden)" in block
    assert not holds_secret({"rows": [{"region": "North"}] * 1000})


def test_a_preview_does_not_render_the_whole_input():
    # 10^6 numbers: reprlib stops after a dozen, so the preview stays cheap.
    text = preview(list(range(1_000_000)), 80)
    assert text.startswith("[0, 1, 2") and len(text) <= 80


def test_a_dict_preview_keeps_key_order_and_short_fields():
    # reprlib sorted the keys, and a long field pushed the first key out of
    # the 80 characters.
    text = preview({"query": "refund", "blob": "x" * 100}, 80)
    assert text.startswith("{'query': 'refund', 'blob': 'xxx")
    path = "data/images/part_a.pgm"
    assert preview(path, 80) == repr(path)


def test_a_template_path_into_none_fails_like_the_bare_path():
    bb = Blackboard()
    bb.set("order", None)
    node = ActionNode(greet, {"name": "Dear {order.customer}"}, "g")
    assert node.tick(bb) == NodeStatus.FAILURE
    assert "'order' is None" in bb.get("error")


def test_zero_preview_chars_shows_names_only():
    block = BTComposer.format_inputs(["a", "b"], {"a": 1, "b": 2}, 0)
    assert block == "AVAILABLE BLACKBOARD KEYS: a, b"


def test_generate_bt_previews_inputs_and_repairs_a_type_error(monkeypatch):
    bad = '{"type": "ACTION", "tool": "mean_brightness", "params": {"image": "part_a"}, ' \
          '"output_key": "mean"}'
    good = ('{"type": "SEQUENCE", "children": ['
            '{"type": "ACTION", "tool": "load_image", "params": {"path": "part_a"}, '
            '"output_key": "img"}, '
            '{"type": "ACTION", "tool": "mean_brightness", "params": {"image": "img"}, '
            '"output_key": "mean"}]}')
    calls = []

    def fake(**kw):
        calls.append(kw["messages"])
        return reply(bad if len(calls) == 1 else good)

    monkeypatch.setattr("orchestree.planning.composer.completion", fake)
    composer = BTComposer("m", validator=PlanValidator(TOOLS))
    tree = composer.generate_bt("mean of part_a", TOOLS, inputs={"part_a": "data/part_a.pgm"})
    assert tree["type"] == "SEQUENCE" and composer.last_report.ok
    assert "- part_a: str = 'data/part_a.pgm'" in calls[0][0]["content"]
    assert "mean_brightness takes dict" in calls[1][-1]["content"]


def test_the_orchestrator_passes_its_settings_through():
    orch = Orchestrator(model="m", tools=list(TOOLS.values()), validate=True,
                        input_preview_chars=0, numeric_list_limit=10)
    assert orch.composer.input_preview_chars == 0
    assert orch.summarizer.numeric_list_limit == 10


def test_a_fixed_plan_gets_the_type_check(monkeypatch):
    monkeypatch.setattr("orchestree.runtime.summarizer.completion", lambda **kw: reply("ok"))
    orch = Orchestrator(model="m", tools=list(TOOLS.values()), validate=True)
    result = orch.run("t", {"part_a": "data/part_a.pgm"},
                      plan=action("mean_brightness", {"image": "part_a"}, "mean"))
    assert not result.validation.ok


# --------------------------------------------------------------- numeric lists

def test_a_long_numeric_list_is_summarised():
    audio = {"rate": 4000, "samples": [0.5, -0.5] * 2000}
    out = compact_numbers(audio, 256)
    assert out["rate"] == 4000
    text = str(out)
    assert "<4000 numbers: min -0.5, max 0.5, mean 0;" in text
    assert len(text) < 200


def test_short_lists_bools_and_mixed_lists_are_kept():
    assert compact_numbers([1, 2, 3], 2) != [1, 2, 3]
    assert compact_numbers([1, 2, 3], 3) == [1, 2, 3]
    assert compact_numbers([True] * 10, 3) == [True] * 10
    assert compact_numbers(["a"] + [1] * 10, 3) == ["a"] + [1] * 10
    assert compact_numbers([[0] * 10, ["x", 1]], 5)[1] == ["x", 1]
    assert compact_numbers(list(range(10)), 0) == list(range(10))


def test_an_image_is_one_array_not_many_short_rows():
    # 64 rows of 64 pixels: no single row is over the limit, the image is.
    image = {"width": 64, "pixels": [[7] * 64 for _ in range(64)]}
    text = str(compact_numbers(image, 256))
    assert "<4096 numbers (64x64): min 7, max 7, mean 7;" in text
    assert compact_numbers([[1, 2], [3, 4]], 256) == [[1, 2], [3, 4]]


def test_an_array_object_is_compacted_like_a_list():
    class FakeArray:   # stands in for numpy.ndarray, which is not installed here
        shape = (2, 300)

        def tolist(self):
            return [[0.5] * 300, [1.5] * 300]

        def __repr__(self):
            return "array(" + "0.5, " * 600 + ")"

    text = str(compact_numbers({"samples": FakeArray()}, 256))
    assert "<600 numbers (2x300): min 0.5, max 1.5, mean 1;" in text


def test_the_summary_prompt_compacts_audio_samples():
    bb = Blackboard()
    bb.set("audio", {"rate": 4000, "samples": [0.1] * 4000}, source="load_audio")
    bb.log_trace("load_audio", "ActionNode", "success", 0.0,
                 {"tool": "load_audio", "output_key": "audio"})
    summarizer = ResponseSummarizer("m")
    leaf = summarizer.extract_leaf_node_data(bb)
    prompt = summarizer.build_summarization_prompt("q", leaf, "success")
    assert "<4000 numbers" in prompt and len(prompt) < 2000
    full = ResponseSummarizer("m", numeric_list_limit=0)
    assert len(full.build_summarization_prompt("q", leaf, "success")) > 10000

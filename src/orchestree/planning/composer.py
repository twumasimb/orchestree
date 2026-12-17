import inspect
import json
import re
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Optional, cast

from litellm import completion

from .. import usage
from ..exemplars import Exemplar, render_exemplar
from ..llm import completion_text
from ..nodes.action import LITERAL
from ..schema import format_returns
from ..tool import Tool
from .inputs import is_hidden, preview
from .prompts import (
    CONTRACTS_SECTION,
    build_bt_generation_prompt,
    build_bt_prompt_with_exemplars,
    insert_before_tools,
)
from .validator import PlanValidator, ValidationReport

if TYPE_CHECKING:
    from orchestree.runlog import OrchestratorLogger


class BTComposer:
    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        system_prompt: str | None = None,
        exemplars: list[Exemplar] | None = None,
        exemplar_sampler: Callable | None = None,
        exemplar_renderer: Callable | None = None,
        validator: PlanValidator | None = None,
        repair: bool = True,
        input_preview_chars: int = 80,
        node_contracts: bool = False,
    ):
        """
        Args:
            system_prompt: The planner's instructions S. None keeps the built-in
                BT prompt. A literal "{tools}" in S marks where the tool block
                goes; otherwise it follows S under "AVAILABLE TOOLS". With S the
                prompt is S, tools, exemplars, then the task, in that order.
            exemplars: Worked exemplars. Without S they are inserted before the
                tools, and the construction argument stays. With S they follow
                the tools.
            exemplar_sampler: callable(task, exemplars) -> the subset to show.
                None shows all of them.
            exemplar_renderer: callable(exemplar, number) -> text of one exemplar.
            validator: PlanValidator run on every composed tree. Its errors are
                sent back to the model for repair (unless repair=False) within
                the max_retries budget. None disables validation.
            input_preview_chars: With the input values known, the built-in
                prompt shows each input as "name: type = preview", the preview
                cut to this many characters. Names alone hid that 'part_a' was
                a file path, not an image. 0 shows names only. An input whose
                name ends in a credential word (api_token, client_secret,
                password, api_key, authorization, cookie), or that holds such a
                key, shows its type only (see planning/inputs.py).
            node_contracts: Tell the planner it may write "ensures" clauses on
                ACTION nodes (a NODE CONTRACTS section before the tools; after
                S when a system prompt is given). Off: the 0.2 prompt, word
                for word. Clauses in a tree run either way.
        """
        self.model = model
        self.input_preview_chars = input_preview_chars
        self.node_contracts = node_contracts
        self.api_key = api_key
        self.system_prompt = system_prompt
        self.exemplars = exemplars
        self.exemplar_sampler = exemplar_sampler
        self.exemplar_renderer = exemplar_renderer or render_exemplar
        self.validator = validator
        self.repair = repair
        self.last_prompt = None
        self.last_response = None
        self.last_report: ValidationReport | None = None
        self.last_attempts: list[dict] = []

    def generate_bt(
        self,
        task: str,
        tools: dict[str, Tool],
        input_keys: list | None = None,
        max_retries: int = 3,
        logger: Optional["OrchestratorLogger"] = None,
        inputs: dict | None = None,
    ) -> dict:
        """Generate a behavior tree from task description.

        Args:
            task: Task description
            tools: Available tools
            input_keys: Available blackboard keys (default: the keys of inputs)
            max_retries: Maximum number of generation attempts
            logger: Optional logger for detailed logging
            inputs: The input values. The prompt then previews each one (see
                input_preview_chars), and the validator checks their types
                against the tools' parameter annotations.

        Returns:
            Behavior tree as dictionary. With a validator, the last tree is
            returned even if it still fails validation after the final attempt;
            last_report says whether it passed.
        """
        if input_keys is None and inputs:
            input_keys = list(inputs)
        prompt = self._build_prompt(task, tools, input_keys, inputs)
        return self.generate_from_prompt(prompt, input_keys=input_keys, max_retries=max_retries,
                                         logger=logger, inputs=inputs)

    _DEFAULT = object()

    def generate_from_prompt(
        self,
        prompt: str,
        input_keys: list | None = None,
        max_retries: int = 3,
        logger: Optional["OrchestratorLogger"] = None,
        inputs: dict | None = None,
        validator=_DEFAULT,
        role: str = "composer",
    ) -> dict:
        """generate_bt's loop on a prompt built elsewhere (a repair or replan prompt).

        validator: the PlanValidator for this call (default: the composer's own;
            None: no validation). role: the label in usage records.
        """
        validator = cast(PlanValidator | None,
                         self.validator if validator is BTComposer._DEFAULT else validator)
        self.last_prompt = prompt
        self.last_report = None
        self.last_attempts = []
        messages = [{"role": "user", "content": prompt}]

        for attempt in range(max_retries):
            attempt_num = attempt + 1

            if logger:
                logger.info(
                    event_type="bt_generation_attempt",
                    message=f"BT generation attempt {attempt_num}/{max_retries}",
                    data={"model": self.model}
                )

            try:
                kwargs = {
                    "model": self.model,
                    "messages": messages
                }
                if self.api_key:
                    kwargs["api_key"] = self.api_key

                started = time.monotonic()
                response = completion(**kwargs)
                usage.from_litellm(role, self.model, response, started)
                self.last_response = completion_text(response)
                bt_json = self._parse_response(response, logger=logger)

            except Exception as e:  # noqa: BLE001  one bad reply is retried
                self.last_attempts.append({"attempt": attempt_num, "error": str(e)})
                if logger:
                    logger.warning(
                        event_type="bt_generation_attempt_failed",
                        message=f"BT generation attempt {attempt_num} failed: {e!s}",
                        data={
                            "attempt": attempt_num,
                            "error": str(e),
                            "error_type": type(e).__name__
                        }
                    )

                if attempt == max_retries - 1:
                    if logger:
                        logger.error(
                            event_type="bt_generation_failed",
                            message=f"Failed to generate valid BT after {max_retries} attempts",
                            data={"max_retries": max_retries, "last_error": str(e)}
                        )
                    raise ValueError(f"Failed to generate valid BT after {max_retries} attempts: {e!s}")
                continue

            if validator is not None:
                report = validator.validate(bt_json, initial_keys=input_keys or (),
                                            inputs=inputs)
                self.last_report = report
                self.last_attempts.append({"attempt": attempt_num, "errors": list(report.errors),
                                           "warnings": list(report.warnings)})
                if not report.ok and self.repair and attempt < max_retries - 1:
                    if logger:
                        logger.warning(
                            event_type="bt_validation_failed",
                            message=f"BT failed validation on attempt {attempt_num}; repairing",
                            data={"errors": report.errors}
                        )
                    messages = messages + [
                        {"role": "assistant", "content": self.last_response},
                        {"role": "user", "content": report.repair_message()},
                    ]
                    continue
            else:
                self.last_attempts.append({"attempt": attempt_num})

            if logger:
                logger.info(
                    event_type="bt_generation_success",
                    message="BT generated successfully",
                    data={"bt_json": bt_json, "attempts": attempt_num}
                )

            return bt_json

        raise ValueError("Failed to generate BT")

    @staticmethod
    def format_tool(name: str, tool: Tool) -> str:
        # Names alone hide defaults and types from the planner, especially
        # optional frame budgets, end times and crop parameters.
        signature = inspect.signature(tool.handler)
        fails = ""
        if getattr(tool, "failure_statuses", None):
            statuses = " | ".join(sorted(tool.failure_statuses))
            fails = f" Fails (its node returns FAILURE) when {tool.status_key} is {statuses}."
        if tool.returns is None:
            return f"- {name}{signature}: {tool.description}{fails}"
        # The declared schema says more than the annotation (-> dict), so it replaces it.
        signature = signature.replace(return_annotation=inspect.Signature.empty)
        return f"- {name}{signature} -> {format_returns(tool.returns)}: {tool.description}{fails}"

    def _exemplar_block(self, task: str) -> str | None:
        if not self.exemplars:
            return None
        chosen = (self.exemplar_sampler(task, list(self.exemplars))
                  if self.exemplar_sampler else list(self.exemplars))
        blocks = [self.exemplar_renderer(e, i + 1) for i, e in enumerate(chosen)]
        return "\n\n".join(["WORKED EXEMPLARS", *blocks])

    @staticmethod
    def format_inputs(input_keys: list, inputs: dict | None, limit: int) -> str:
        """The input block of the built-in prompt.

        Names only when the values are unknown or limit is 0; otherwise one
        "- name: type = preview" line per key, plus how to pass a key's name
        as text.
        """
        if not inputs or limit <= 0:
            return f"AVAILABLE BLACKBOARD KEYS: {', '.join(input_keys)}"
        lines = ["AVAILABLE BLACKBOARD KEYS (inputs, with their type and a preview of the value):"]
        for key in input_keys:
            if key not in inputs:
                lines.append(f"- {key}")
                continue
            value = inputs[key]
            kind = type(value).__name__
            if isinstance(value, (list, tuple, dict)):
                kind += f", {len(value)} items"
            if is_hidden(key, value):
                lines.append(f"- {key}: {kind} (value hidden)")
                continue
            lines.append(f"- {key}: {kind} = {preview(value, limit)}")
        lines.append('A parameter value that names one of these keys is replaced by its value; to '
                     f'pass the name itself as text, write {{"{LITERAL}": "name"}}. Inside a longer '
                     'string, "{name}" puts the value in the text.')
        return "\n".join(lines)

    def _build_prompt(self, task: str, tools: dict[str, Tool], input_keys: list | None = None,
                      inputs: dict | None = None) -> str:
        tools_str = "\n".join(self.format_tool(name, tool) for name, tool in tools.items())

        if input_keys:
            blackboard_keys = self.format_inputs(list(input_keys), inputs, self.input_preview_chars)
        else:
            blackboard_keys = "Initial blackboard will contain user-provided inputs"

        exemplar_block = self._exemplar_block(task)
        if self.system_prompt is None:
            if exemplar_block is None:
                prompt = build_bt_generation_prompt(task, tools_str, blackboard_keys)
            else:
                prompt = build_bt_prompt_with_exemplars(task, tools_str, blackboard_keys,
                                                        exemplar_block)
            return insert_before_tools(prompt, CONTRACTS_SECTION) if self.node_contracts else prompt

        system_prompt = self.system_prompt
        if self.node_contracts:
            # The section is not a template: its braces must not meet .replace below.
            system_prompt = system_prompt.rstrip() + "\n\n" + CONTRACTS_SECTION
        if "{tools}" in system_prompt:
            head = system_prompt.replace("{tools}", tools_str)
        else:
            head = system_prompt.rstrip() + "\n\nAVAILABLE TOOLS\n" + tools_str
        parts = [head]
        if exemplar_block is not None:
            parts.append(exemplar_block)
        parts.append(task)
        return "\n\n".join(parts)

    def _parse_response(self, response, logger: Optional["OrchestratorLogger"] = None) -> dict:
        """Parse and extract JSON from LLM response."""
        content = completion_text(response)
        # A reply may lead with a <reasoning> or <plan> block whose braces would
        # confuse the searches below; the tree is what follows it.
        for closing in ("</reasoning>", "</plan>"):
            if closing in content:
                content = content.split(closing, 1)[1].strip() or content

        bt = None

        # Try direct JSON parsing
        try:
            bt = json.loads(content)
        except json.JSONDecodeError:
            pass

        # Try extracting from ```json``` block
        if bt is None:
            json_match = re.search(r'```json\s*(\{.*?\})\s*```', content, re.DOTALL)
            if json_match:
                bt = json.loads(json_match.group(1))

        # Try extracting from ``` ``` block
        if bt is None:
            json_match = re.search(r'```\s*(\{.*?\})\s*```', content, re.DOTALL)
            if json_match:
                bt = json.loads(json_match.group(1))

        # Try finding any JSON object
        if bt is None:
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                try:
                    bt = json.loads(json_match.group(0))
                except json.JSONDecodeError:
                    bt = self._largest_json_object(content)
                    if bt is None:
                        raise

        if bt is None:
            if logger:
                logger.error(
                    event_type="json_extraction_failed",
                    message="Failed to extract valid JSON from response",
                    data={"content": content[:500]}
                )
            raise ValueError("Could not extract valid JSON from LLM response")

        return self._normalize_bt(bt)

    @staticmethod
    def _largest_json_object(content: str):
        """The largest decodable JSON object with a "type" field, or None."""
        decoder = json.JSONDecoder()
        best, best_len = None, 0
        for i, ch in enumerate(content):
            if ch != "{":
                continue
            try:
                obj, end = decoder.raw_decode(content, i)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "type" in obj and end - i > best_len:
                best, best_len = obj, end - i
        return best

    def _normalize_bt(self, bt: dict) -> dict:
        """Normalize LLM-generated BT nodes to fix common structural deviations."""
        if not isinstance(bt, dict):
            return bt

        node_type = bt.get("type")

        # Fix flat CONDITION nodes: {type, op, key, value?} → {type, cond: {op, key, value?}}
        if node_type == "CONDITION" and "cond" not in bt and "op" in bt and "key" in bt:
            cond = {"op": bt["op"], "key": bt["key"]}
            if "value" in bt:
                cond["value"] = bt["value"]
            return {"type": "CONDITION", "cond": cond}

        # Recursively normalize children
        if "children" in bt:
            bt = {**bt, "children": [self._normalize_bt(child) for child in bt["children"]]}

        return bt

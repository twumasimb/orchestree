"""
Response summarization for Orchestree.

The ResponseSummarizer extracts outputs from leaf action nodes and synthesizes
them into a natural language response based on the original user query.
"""

import numbers
import time
from typing import TYPE_CHECKING, Any, Optional

from litellm import completion

from .. import usage
from ..blackboard import Blackboard
from ..llm import completion_text
from ..verification import CONTRACT_ERRORS

if TYPE_CHECKING:
    from orchestree.runlog import OrchestratorLogger

# answer_instructions also go in a system message. The caller's format wins
# where it conflicts with the prompt's general guidance; where it is silent
# (say, on what to do after a failed step) that guidance still holds. In a
# live check on six fixed calculator trees this lifted format compliance from
# 0.63 to 1.00 (60/60); a precedence line in the user prompt added nothing.
SYSTEM_FORMAT_HEADER = ("Follow this answer format exactly. Where the request's other guidance "
                        "conflicts with it, the format wins:")

_HEAD = 8   # items shown at the start of a compacted numeric list


def _is_number(v) -> bool:
    # numbers.Real takes numpy scalars as well as int and float.
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


class _Compacted(str):
    """A summary that prints without quotes inside a container's repr."""

    def __repr__(self) -> str:
        return str(self)


def _flatten_numbers(value, out: list) -> bool:
    """Append every number in a list nested only of lists; False if anything else is there."""
    for v in value:
        if isinstance(v, (list, tuple)):
            if not _flatten_numbers(v, out):
                return False
        elif _is_number(v):
            out.append(v)
        else:
            return False
    return True


def _shape(value) -> str:
    dims = []
    while isinstance(value, (list, tuple)):
        dims.append(len(value))
        if not value:
            break
        value = value[0]
    return "x".join(map(str, dims))


def compact_numbers(value, limit: int):
    """value with every numeric array of more than `limit` numbers replaced by a summary.

    A numeric array is a list of numbers, or lists nested only of numbers (an
    image's rows: 64 lists of 64 pixels count as 4,096). Dicts, lists and
    tuples are walked; other values are returned unchanged. limit <= 0 turns
    this off.
    """
    if limit <= 0:
        return value
    if hasattr(value, "tolist") and hasattr(value, "shape"):
        value = value.tolist()   # a numpy array: its repr would print in full
    if isinstance(value, dict):
        return {k: compact_numbers(v, limit) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        flat: list = []
        if _flatten_numbers(value, flat) and len(flat) > limit:
            shape = _shape(value)
            shape = f" ({shape})" if "x" in shape else ""
            head = ", ".join(str(int(v)) if isinstance(v, numbers.Integral) else f"{float(v):.6g}"
                             for v in flat[:_HEAD])
            mean = sum(flat) / len(flat)
            return _Compacted(f"<{len(flat)} numbers{shape}: min {min(flat):g}, max {max(flat):g}, "
                              f"mean {mean:.4g}; first {_HEAD}: [{head}, ...]>")
        return type(value)(compact_numbers(v, limit) for v in value)
    return value


class ResponseSummarizer:
    """Synthesizes natural language responses from behavior tree execution results."""

    def __init__(self, model: str, provider: str = "litellm", api_key: str | None = None,
                 answer_instructions: str | None = None, numeric_list_limit: int = 256,
                 verify_answers: bool = False):
        """
        Initialize the response summarizer.

        Args:
            model: LLM model to use for summarization
            provider: Provider type (default: litellm)
            api_key: Optional API key for the provider
            answer_instructions: Required answer format (e.g. 'End with "Final
                Answer: (X)"'). When set, the summarizer answers from whatever
                evidence exists even if execution was partial or failed, and
                follows these instructions, instead of explaining the failure.
                None keeps the default behaviour.
            numeric_list_limit: A list of more than this many numbers, at any
                depth of an output, is shown in the prompt as its length, range,
                mean and first few items. A second of audio was 4,000 samples,
                and the model estimated a frequency from them instead of using
                the tool's answer. 0 shows every list in full.
            verify_answers: Ask for a citation block before the answer (see
                runtime/answer_check.py), and drop the instruction to commit
                to an answer when execution failed: the answer may be marked
                unresolved instead.
        """
        self.model = model
        self.provider = provider
        self._api_key = api_key
        self.answer_instructions = answer_instructions
        self.numeric_list_limit = numeric_list_limit
        self.verify_answers = verify_answers
        # The summary call's error from the last summarize(), or None.
        self.last_error: str | None = None

    def extract_leaf_node_data(self, blackboard: Blackboard) -> list[dict[str, Any]]:
        """
        Extract data from leaf action nodes that executed successfully.

        Args:
            blackboard: The execution blackboard containing trace and history

        Returns:
            List of dicts containing node name, inputs, outputs, and status
        """
        # An ACTION tick writes once (its output_key on success, "error" on
        # failure) and then logs its trace entry. The blackboard numbers writes
        # and trace entries from one counter, so a node's write is the latest
        # unclaimed write from its source, with its key, numbered before its
        # trace entry. Matching by source name alone gave every node that
        # shares a tool all of that tool's writes.
        pending: dict[str, list[dict]] = {}
        for h in blackboard.get_history():
            if h["action"] == "set":
                pending.setdefault(h["source"], []).append(h)

        def claim(source: str, key: str | None, before: int | None) -> dict | None:
            writes = pending.get(source, [])
            order = range(len(writes) - 1, -1, -1) if before is not None else range(len(writes))
            for i in order:
                h = writes[i]
                if before is not None and h.get("seq", 0) >= before:
                    continue
                if key is None or h["key"] == key:
                    return writes.pop(i)
            return None

        leaf_data = []
        for node in blackboard.get_trace():
            if node["type"] != "ActionNode":
                continue
            node_name = node["node"]
            status = node["status"]
            details = node.get("details") or {}
            # A node that failed a declared status or a contract wrote its
            # result first; that result is still evidence (labelled FAILURE).
            status_failure = status == "failure" and details.get("error_type") in CONTRACT_ERRORS
            if status == "failure" and not status_failure:
                key = "error"
            elif details.get("tool"):
                key = details.get("output_key") or f"{details['tool']}_result"
            else:
                key = None  # no details: take the next write from this source
            write = claim(node_name, key, node.get("seq"))

            outputs = {}
            if status == "failure" and details.get("error") is not None:
                outputs["error"] = details["error"]   # the node's own error, from its trace
            if write is not None and (status != "failure" or status_failure):
                # A failed status or contract still wrote its result: keep it as evidence.
                outputs[write["key"]] = write["value"]

            leaf_data.append({
                "node_name": node_name,
                "status": status,
                "duration": node["duration"],
                "outputs": outputs,
            })

        return leaf_data

    def determine_execution_status(self, blackboard: Blackboard) -> str:
        """
        Determine overall execution status from the blackboard.

        Args:
            blackboard: The execution blackboard

        Returns:
            One of: "success", "partial", "failure"
        """
        trace = blackboard.get_trace()

        if not trace:
            return "failure"

        action_nodes = [e for e in trace if e["type"] == "ActionNode"]

        if not action_nodes:
            return "failure"

        successful = sum(1 for node in action_nodes if node["status"] == "success")
        failed = sum(1 for node in action_nodes if node["status"] == "failure")

        if failed == 0:
            return "success"
        elif successful > 0:
            return "partial"
        else:
            return "failure"

    def build_summarization_prompt(
        self,
        query: str,
        leaf_data: list[dict[str, Any]],
        execution_status: str
    ) -> str:
        """
        Build the prompt for the summarization LLM.

        Args:
            query: Original user query
            leaf_data: Extracted data from leaf action nodes
            execution_status: Overall execution status

        Returns:
            The complete summarization prompt
        """
        # Format leaf node outputs for the prompt
        outputs_text = []
        for node in leaf_data:
            node_status = node["status"]
            node_name = node["node_name"]

            if node["outputs"]:
                for key, value in node["outputs"].items():
                    # In full, except long numeric lists: tool outputs put
                    # `answer` after frames and timestamps, so a cut by length
                    # hides it from the answer step.
                    value_str = str(compact_numbers(value, self.numeric_list_limit))

                    outputs_text.append(
                        f"- [{node_status.upper()}] {node_name} → {key}: {value_str}"
                    )
            else:
                outputs_text.append(
                    f"- [{node_status.upper()}] {node_name} (no output captured)"
                )

        outputs_section = "\n".join(outputs_text) if outputs_text else "No outputs captured"

        if self.verify_answers:
            from .answer_check import CITATION_INSTRUCTIONS
            fmt = (f"\n\nRequired answer format (after the block):\n{self.answer_instructions}"
                   if self.answer_instructions else "")
            return f"""You are answering a query from the outputs of a behavior tree's actions.

Original User Query:
{query}

Execution Status: {execution_status.upper()}

Outputs from Executed Actions:
{outputs_section}

Your task:
- Answer the user's original query only from the outputs above
- Do not state anything the outputs do not show
- If execution was partial or failed, answer only from the evidence that is there; if it does not support an answer, say what is missing and mark the answer unresolved
- Do not include technical details about the behavior tree itself unless necessary for clarity

{CITATION_INSTRUCTIONS}{fmt}

Generate your response now:"""

        if self.answer_instructions:
            return f"""You are synthesizing a response based on the execution of a behavior tree.

Original User Query:
{query}

Execution Status: {execution_status.upper()}

Outputs from Executed Actions:
{outputs_section}

Your task:
- Answer the user's original query from the outputs above
- If execution was partial or failed, still answer from whatever evidence the outputs contain; say briefly what was missing, then commit to the best-supported answer
- Reference specific outputs when relevant
- Do not include technical details about the behavior tree itself unless necessary for clarity

Required answer format:
{self.answer_instructions}

Generate your response now:"""

        prompt = f"""You are synthesizing a natural language response based on the execution of a behavior tree.

Original User Query:
{query}

Execution Status: {execution_status.upper()}

Outputs from Executed Actions:
{outputs_section}

Your task:
- Synthesize the above outputs into a coherent, natural language response that answers the user's original query
- If execution was successful, provide a complete answer based on all available outputs
- If execution was partial, explain what was completed and what failed
- If execution failed, explain what went wrong based on any error information
- Be concise but informative
- Reference specific outputs when relevant
- Do not include technical details about the behavior tree itself unless necessary for clarity

Generate your response now:"""

        return prompt

    def build_messages(
        self,
        query: str,
        leaf_data: list[dict[str, Any]],
        execution_status: str
    ) -> list[dict[str, str]]:
        """The chat messages for the summary call.

        With answer_instructions, a system message carries them as well, so
        the format outranks the prompt's own guidance (such as committing to
        an answer after a failed step) when the two disagree.
        """
        messages = [{"role": "user",
                     "content": self.build_summarization_prompt(query, leaf_data, execution_status)}]
        if self.answer_instructions:
            messages.insert(0, {"role": "system",
                                "content": f"{SYSTEM_FORMAT_HEADER}\n{self.answer_instructions}"})
        return messages

    def summarize(
        self,
        query: str,
        blackboard: Blackboard,
        execution_status: str | None = None,
        logger: Optional["OrchestratorLogger"] = None
    ) -> str:
        """Generate a natural language summary of the execution results.

        If the summary call fails, returns fallback_summary() and records the
        error in last_error; it does not raise.
        """
        self.last_error = None
        if logger:
            logger.info(
                event_type="summarization_started",
                message="Summarizing execution results"
            )

        # Extract leaf node data
        leaf_data = self.extract_leaf_node_data(blackboard)

        # Determine execution status if not provided
        if execution_status is None:
            execution_status = self.determine_execution_status(blackboard)

        kwargs = {
            "model": self.model,
            "messages": self.build_messages(query, leaf_data, execution_status),
        }

        if self._api_key:
            kwargs["api_key"] = self._api_key

        try:
            started = time.monotonic()
            response = completion(**kwargs)
            usage.from_litellm("summarizer", self.model, response, started)
            summary = completion_text(response)
        except Exception as e:  # noqa: BLE001  a failed summary must not lose the run
            # The tree already ran. Some routes reject a system message, and a
            # network error here used to raise out of run() and drop the trace.
            if logger:
                logger.error(
                    event_type="summarization_failed",
                    message=f"Summary call failed: {e!s}",
                    data={"error": str(e), "error_type": type(e).__name__}
                )
            self.last_error = f"summary call failed: {type(e).__name__}: {e}"
            return self.fallback_summary(leaf_data, execution_status, e, self.numeric_list_limit)

        if logger:
            logger.info(
                event_type="summarization_completed",
                message="Summarization complete",
                data={"summary": summary[:200]}
            )

        return summary

    @staticmethod
    def fallback_summary(leaf_data: list[dict[str, Any]], execution_status: str,
                         error: Exception, numeric_list_limit: int = 256) -> str:
        """Plain text of the outputs, for when the summary call itself fails."""
        header = (f"Summary unavailable ({type(error).__name__}: {error}). "
                  f"Execution status: {execution_status}. Outputs:")
        lines = [header]
        for node in leaf_data:
            for key, value in node["outputs"].items():
                shown = compact_numbers(value, numeric_list_limit)
                lines.append(f"- [{node['status']}] {node['node_name']} -> {key}: {shown}")
        if len(lines) == 1:
            lines.append("- none captured")
        return "\n".join(lines)

    def summarize_error(
        self,
        query: str,
        error: str,
        phase: str = "execution",
        logger: Optional["OrchestratorLogger"] = None
    ) -> str:
        """Generate a user-friendly explanation of an error.

        Args:
            query: Original user query
            error: The error message/traceback
            phase: Which phase failed (composition, parsing, execution)
            logger: Optional logger

        Returns:
            User-friendly error explanation
        """
        if logger:
            logger.info(
                event_type="error_summarization_started",
                message=f"Summarizing {phase} error"
            )

        prompt = f"""You are explaining a system error to a user in simple, friendly terms.

The user asked: "{query}"

The system failed during the {phase} phase with this error:
{error}

Your task:
- Explain what went wrong in simple, non-technical language
- Be concise (2-3 sentences max)
- If the error suggests a fixable issue (like a timeout or API problem), mention that it might work if they try again
- Don't blame the user
- Don't include technical details like stack traces

Generate your explanation now:"""

        kwargs = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3
        }

        if self._api_key:
            kwargs["api_key"] = self._api_key

        try:
            started = time.monotonic()
            response = completion(**kwargs)
            usage.from_litellm("summarizer_error", self.model, response, started)
            summary = completion_text(response)
        except Exception:  # noqa: BLE001  a failed summary still returns text
            # If summarization itself fails, return a generic message
            summary = f"Sorry, I wasn't able to complete your request. The system encountered an error during {phase}. Please try again."

        if logger:
            logger.info(
                event_type="error_summarization_completed",
                message="Error summarization complete",
                data={"summary": summary[:200]}
            )

        return summary
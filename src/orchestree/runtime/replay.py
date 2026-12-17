"""Rebuild a blackboard from a stored run, to re-run only the answer step.

A stored run keeps the final blackboard values and the node trace
(ExecutionResult.diagnostics()["trace"]). That is enough to replay the writes
in tick order, so that ResponseSummarizer and answer verification attribute
each output to the node that wrote it, as in the live run:

    bb = replay_blackboard(record["blackboard"], record["diagnostics"]["trace"])
    result = orchestrator.answer(task, bb, execution_status="success")

Only the final value of each key is stored, so a key written twice replays its
last value at both writes. Keys no ACTION wrote are replayed first as inputs.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ..blackboard import Blackboard
from ..verification import CONTRACT_ERRORS

_SOURCE_INPUT = "user_input"


def written_key(entry: dict) -> str | None:
    """The key an ACTION trace entry wrote, or None (not an ACTION, or no details)."""
    if entry.get("type") != "ActionNode":
        return None
    details = entry.get("details") or {}
    if entry.get("status") == "failure" and details.get("error_type") not in CONTRACT_ERRORS:
        return "error"
    if not details.get("tool"):
        return None
    return details.get("output_key") or f"{details['tool']}_result"


def replay_blackboard(values: dict[str, Any], trace: Iterable[dict],
                      inputs: Iterable[str] | None = None) -> Blackboard:
    """A Blackboard with the stored values written in the order the trace implies.

    values: the run's final blackboard (key -> value).
    trace: the run's node trace, in tick order, each entry with node, type,
        status and details (as in ExecutionResult.node_trace).
    inputs: the keys to write first as inputs; default every key that no
        ACTION in the trace wrote.
    """
    entries = list(trace)
    written = {k for k in (written_key(e) for e in entries) if k}
    input_keys = list(inputs) if inputs is not None else [k for k in values if k not in written]
    bb = Blackboard()
    for key in input_keys:
        if key in values:
            bb.set(key, values[key], source=_SOURCE_INPUT)
    for entry in entries:
        key = written_key(entry)
        if key is not None:
            details = entry.get("details") or {}
            if key == "error":
                bb.set("error", values.get("error", details.get("error")), source=entry["node"])
            elif key in values:
                bb.set(key, values[key], source=entry["node"])
        bb.log_trace(entry["node"], entry["type"], entry["status"],
                     float(entry.get("duration", 0.0)), details=entry.get("details"))
    return bb

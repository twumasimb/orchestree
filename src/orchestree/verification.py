"""Programmatic verification: what each check looked at, and whether it held.

Every check orchestree runs records one ClauseResult:

  status      a tool returned a status it declares a failure (Tool.failure_statuses)
  tool_check  a check function the tool's author attached (@tool(checks=[...]))
  ensures     a clause the planner wrote on an ACTION node ("ensures": [...])
  answer      a check on the answer step's citations (Orchestrator(verify_answers=True))

ACTION nodes put theirs in their trace details under "checks"; the answer step
adds its own. VerificationReport gathers them for ExecutionResult.verification.

A program decides whether a clause holds. Nothing here asks a model.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

KINDS = ("status", "tool_check", "ensures", "answer")
# error_type values whose node wrote its result before failing. The result
# stays evidence: the summarizer shows it and a citation can point at it,
# though it cannot support an answer.
CONTRACT_ERRORS = ("ToolStatus", "ContractViolation")

_PREVIEW = 200


def preview(value: Any, limit: int = _PREVIEW) -> Any:
    """A JSON-safe stand-in for a value: scalars as they are, anything else as cut repr."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    text = value if isinstance(value, str) else repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


@dataclass
class ClauseResult:
    """One check and its outcome.

    kind: one of KINDS. name: the check, readable ("equals $out.status ok",
    "window_has_both_ends"). held: whether it held. node: the node it ran on,
    if any. seen: a preview of the value it looked at. message: why it did
    not hold. source: who wrote the check (tool, planner, library, caller).
    clause: the clause as written, for an ensures.
    """

    kind: str
    name: str
    held: bool
    node: str | None = None
    seen: Any = None
    message: str = ""
    source: str = ""
    clause: dict | None = None

    def to_dict(self) -> dict:
        out = asdict(self)
        out["seen"] = preview(self.seen)
        return {k: v for k, v in out.items() if v not in (None, "")}

    @classmethod
    def from_dict(cls, data: dict) -> ClauseResult:
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass
class VerificationReport:
    """Every check of a run, held or not.

    answer_status: "verified" or "unresolved" when the answer step was
    verified; None when answer verification was off.
    citations, computations, conflicts: what the answer step stated, as parsed.
    """

    results: list[ClauseResult] = field(default_factory=list)
    answer_status: str | None = None
    claimed_answer: Any = None
    citations: list = field(default_factory=list)
    computations: list = field(default_factory=list)
    conflicts: list = field(default_factory=list)

    @property
    def held(self) -> list[ClauseResult]:
        return [r for r in self.results if r.held]

    @property
    def violated(self) -> list[ClauseResult]:
        return [r for r in self.results if not r.held]

    @property
    def ok(self) -> bool:
        """No check failed anywhere in the run (node checks and answer checks)."""
        return not self.violated

    @property
    def unresolved_reasons(self) -> list[str]:
        """Why the answer is unresolved: the messages of the violated answer checks."""
        return [r.message for r in self.results if r.kind == "answer" and not r.held]

    def of_kind(self, kind: str) -> list[ClauseResult]:
        return [r for r in self.results if r.kind == kind]

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "answer_status": self.answer_status,
            "unresolved_reasons": self.unresolved_reasons,
            "claimed_answer": preview(self.claimed_answer),
            "citations": self.citations,
            "computations": self.computations,
            "conflicts": self.conflicts,
            "counts": {"checked": len(self.results), "violated": len(self.violated)},
            "results": [r.to_dict() for r in self.results],
        }

    @classmethod
    def from_dict(cls, data: dict) -> VerificationReport:
        return cls(results=[ClauseResult.from_dict(r) for r in data.get("results", [])],
                   answer_status=data.get("answer_status"),
                   claimed_answer=data.get("claimed_answer"),
                   citations=list(data.get("citations") or []),
                   computations=list(data.get("computations") or []),
                   conflicts=list(data.get("conflicts") or []))

    @classmethod
    def from_trace(cls, trace: Iterable[dict]) -> VerificationReport:
        """The node checks recorded in a run's trace, in tick order."""
        results = []
        for entry in trace:
            details = entry.get("details") or {}
            for item in details.get("checks") or ():
                result = item if isinstance(item, ClauseResult) else ClauseResult.from_dict(item)
                if result.node is None:
                    result.node = entry.get("node")
                results.append(result)
        return cls(results=results)

    def lines(self) -> list[str]:
        """One line per violated check, then the answer verdict, for logs."""
        out = [f"VIOLATED {r.kind} {r.name}" + (f" on {r.node}" if r.node else "")
               + (f": {r.message}" if r.message else "") for r in self.violated]
        if self.answer_status is not None:
            out.append(f"answer {self.answer_status}")
        return out

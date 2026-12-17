"""The value ``Orchestrator.run`` returns."""

from typing import Any

from .blackboard import Blackboard
from .runlog import ExecutionLog
from .verification import VerificationReport


class ExecutionResult:
    def __init__(
        self,
        answer: Any,
        duration: float,
        bt_json: dict,
        trace: list,
        blackboard: Blackboard,
        execution_log: ExecutionLog | None = None,
        phase: str | None = None,
        status: str | None = None,
        error: str | None = None,
        validation=None,
        attempts: list | None = None,
        verification: VerificationReport | None = None,
        recoveries: list | None = None,
        initial_bt_json: dict | None = None,
    ):
        """Execution result with answer and comprehensive logging.

        Args:
            answer: The final answer/result
            duration: Execution duration in seconds
            bt_json: Generated behavior tree JSON
            trace: Execution trace
            blackboard: Final blackboard state
            execution_log: Comprehensive execution log (optional for backward compatibility)
            phase: The last phase reached: composition, parsing or execution;
                summarization when the tree ran but the summary call failed
            status: The tree's final status when it executed
            error: The composition or parsing error, when one stopped the run;
                with phase summarization, the summary call's error (the answer
                is then a plain list of the outputs, and the trace is complete)
            validation: The PlanValidator report for the executed tree, if any
            attempts: One entry per composition attempt
            verification: Every check of the run (node checks from the trace,
                answer checks when answers are verified). None: built from
                the trace on first use.
            recoveries: One record per recovery after the tree failed
                (Orchestrator(recovery=...)): strategy, node, trigger, goal,
                the subtree or new tree, planner attempts, outcome.
            initial_bt_json: The tree as first planned, when recovery changed it;
                bt_json (show_bt) is then the tree as it finally ran.
        """
        self.answer = answer
        self.duration = duration
        self._bt_json = bt_json
        self._trace = trace
        self._blackboard = blackboard
        self.execution_log = execution_log
        self.phase = phase
        self.status = status
        self.error = error
        self.validation = validation
        self.attempts = attempts or []
        self._verification = verification
        self.recoveries = recoveries or []
        self.initial_bt_json = initial_bt_json if initial_bt_json is not None else bt_json

    @property
    def verification(self) -> VerificationReport:
        """Every check the run made, held or not: tool statuses, tool checks,
        ensures clauses, and the answer checks when answers are verified."""
        if self._verification is None:
            self._verification = VerificationReport.from_trace(self._trace)
        return self._verification

    @property
    def answer_status(self) -> str | None:
        """'verified' or 'unresolved' when answers are verified, else None.
        An unresolved answer is still returned in `answer`; this says that
        the program could not confirm it from the evidence."""
        return self.verification.answer_status

    @property
    def blackboard(self):
        """The run's Blackboard (values, history and trace), as passed in."""
        return self._blackboard

    @property
    def node_trace(self) -> list:
        """The execution trace in JSON-safe form, one entry per ticked node, in tick order."""
        out = []
        for i, entry in enumerate(self._trace):
            item = {"index": i, "node": entry["node"], "type": entry["type"],
                    "status": entry["status"], "duration": round(entry["duration"], 4)}
            if entry.get("details"):
                item["details"] = _json_safe(entry["details"])
            out.append(item)
        return out

    @property
    def first_failure(self) -> dict | None:
        """The first ACTION or CONDITION that failed, with its error or what it saw."""
        for item in self.node_trace:
            if item["type"] in ("ActionNode", "ConditionNode") and item["status"] == "failure":
                return item
        return None

    @property
    def failed_guards(self) -> list:
        """Every CONDITION that failed, with its key, whether it resolved, and the keys present."""
        return [item for item in self.node_trace
                if item["type"] == "ConditionNode" and item["status"] == "failure"]

    def diagnostics(self) -> dict:
        """Everything a record needs to attribute a failure without replaying the tree."""
        validation = self.validation
        return {
            "phase": self.phase,
            "status": self.status,
            "error": self.error,
            "first_failure": self.first_failure,
            "failed_guards": self.failed_guards,
            "validation": validation.to_dict() if validation is not None else None,
            "composition_attempts": _json_safe(self.attempts),
            "verification": _json_safe(self.verification.to_dict()),
            "recoveries": _json_safe(self.recoveries),
            "trace": self.node_trace,
        }

    def show_bt(self) -> dict:
        """Return the behavior tree JSON."""
        return self._bt_json

    def show_trace(self) -> list:
        """Return the execution trace."""
        return self._trace

    def show_history(self) -> list:
        """Return the blackboard history."""
        return self._blackboard.get_history()

    def show_blackboard(self) -> dict:
        """Return the blackboard state as a dictionary."""
        return self._blackboard.to_dict()

    def show_log(self, format: str = "text", truncate_at: int = 100, min_level: str | None = None) -> str:
        """Get execution log in specified format.

        Args:
            format: 'text' or 'jsonl'
            truncate_at: Character limit for truncating large values in text format
            min_level: Minimum log level to include

        Returns:
            Formatted log string
        """
        if self.execution_log is None:
            return "(No execution log available - logging may be disabled)"

        if format == "text":
            text = self.execution_log.to_text(truncate_at=truncate_at, min_level=min_level)
            lines = self.verification.lines()
            if lines:
                text = text.rstrip("\n") + "\n\nVERIFICATION\n" + "\n".join(f"  {x}" for x in lines)
            return text
        elif format == "jsonl":
            return self.execution_log.to_jsonl(min_level=min_level)
        else:
            raise ValueError(f"Unknown format: {format}. Use 'text' or 'jsonl'.")

    def __repr__(self):
        log_info = f", log={self.execution_log.run_id}" if self.execution_log else ""
        return f"ExecutionResult(answer={self.answer}, duration={self.duration:.2f}s{log_info})"


def _json_safe(value):
    """Recursively convert a value to JSON-serialisable types (repr as a last resort)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return repr(value)

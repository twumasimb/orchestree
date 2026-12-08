"""
Condition Node for Behavior Trees.

A leaf node that evaluates blackboard conditions without making tool calls.
Returns SUCCESS if condition is true, FAILURE if false.
"""


from ..blackboard import Blackboard
from ..node import Node
from ..status import NodeStatus
from .condition_evaluator import get_evaluator


class ConditionNode(Node):
    """
    Evaluates a condition against the blackboard.

    CONDITION nodes are used as guards/preconditions before expensive actions,
    or to implement state-based branching in behavior trees.

    Unlike ACTION nodes, CONDITION nodes:
    - Never call tools
    - Return only SUCCESS or FAILURE (never RUNNING)
    - Execute instantaneously
    - Do not modify the blackboard

    Example condition formats:
        {"op": "exists", "key": "architecture"}
        {"op": "equals", "key": "status", "value": "ready"}
        {"op": "gt", "key": "retry_count", "value": 3}
    """

    def __init__(self, condition: dict, name: str | None = None):
        """
        Initialize a CONDITION node.

        Args:
            condition: Condition dictionary with structure:
                {
                    "op": "operator_name",
                    "key": "blackboard_key",
                    "value": optional_comparison_value
                }
            name: Optional custom name for the node
        """
        super().__init__(name or "Condition")
        self.condition = condition
        self._evaluator = get_evaluator()

        # Validate condition structure at initialization
        self._validate_condition()

    def _validate_condition(self) -> None:
        """
        Validate condition structure at node creation time.

        Raises:
            ValueError: If condition structure is invalid
        """
        if not isinstance(self.condition, dict):
            raise ValueError(  # noqa: TRY004  callers expect ValueError
                f"Condition must be a dictionary, got {type(self.condition)}"
            )

        if "op" not in self.condition:
            raise ValueError("Condition must have 'op' field")

        if "key" not in self.condition:
            raise ValueError("Condition must have 'key' field")

        # Note: We don't validate that the key exists in the blackboard yet,
        # since the blackboard may be populated dynamically during execution

    def _execute(self, blackboard: Blackboard) -> NodeStatus:
        """
        Evaluate the condition against the blackboard.

        Args:
            blackboard: The blackboard to evaluate against

        Returns:
            NodeStatus.SUCCESS if condition is true
            NodeStatus.FAILURE if condition is false or evaluation error occurs

        Note:
            CONDITION nodes never return RUNNING - evaluation is instantaneous.
        """
        try:
            result = self._evaluator.evaluate(blackboard, self.condition)

            if result:
                return NodeStatus.SUCCESS
            else:
                self._details = self._diagnose(blackboard)
                return NodeStatus.FAILURE

        except Exception as e:  # noqa: BLE001  a bad condition fails the node
            # Log error to blackboard for debugging
            error_msg = f"ConditionNode '{self.name}' evaluation error: {e!s}"
            blackboard.set("_last_condition_error", error_msg, source=self.name)
            self._details = {**self._diagnose(blackboard), "error": str(e)}

            # Conditions that fail to evaluate are treated as FAILURE
            return NodeStatus.FAILURE

    def _diagnose(self, blackboard: Blackboard) -> dict:
        """What a failing guard saw: whether its key resolved, the value, and the keys present.

        For an unresolved path, `available` lists the fields that do exist one
        level above the first step that failed, which is what distinguishes "the
        tool found nothing" from "the guard asks for a field the tool never
        emits".
        """
        from ..blackboard import describe_miss

        raw_key = self.condition.get("key")
        key = raw_key if isinstance(raw_key, str) else ""
        details = {"cond": dict(self.condition), "resolved": blackboard.has(key),
                   "present_keys": blackboard.keys()}
        if details["resolved"]:
            preview = repr(blackboard.get(key))
            details["value_preview"] = preview if len(preview) <= 200 else preview[:197] + "..."
            return details
        miss = describe_miss(blackboard.to_dict(), str(key))
        if miss.get("missing") == str(key).split(".")[0].split("[")[0]:
            details["missing"] = miss["missing"]
        else:
            details.update(miss)
        return details

    def __repr__(self):
        """String representation for debugging."""
        op = self.condition.get("op", "unknown")
        key = self.condition.get("key", "unknown")
        value = self.condition.get("value", None)

        if value is not None:
            return f"ConditionNode(name={self.name}, op={op}, key={key}, value={value})"
        else:
            return f"ConditionNode(name={self.name}, op={op}, key={key})"

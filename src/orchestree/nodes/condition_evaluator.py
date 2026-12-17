"""
Condition Evaluator for Behavior Tree CONDITION nodes.

This module provides an extensible operator registry pattern for evaluating
blackboard conditions without requiring tool calls.
"""

import re
from collections.abc import Callable
from typing import Any

from ..blackboard import Blackboard
from .action import LITERAL, is_literal

# Operators that compare against a "value"; the others ignore it.
OPERATORS_WITH_VALUE = frozenset({"equals", "not_equals", "gt", "gte", "lt", "lte", "contains",
                                  "between", "len_gt", "matches"})


class ConditionEvaluator:
    """
    Evaluates conditions against blackboard state using registered operators.

    Supports operators: exists, not_exists, equals, not_equals, gt, gte, lt, lte,
    contains, is_true, is_false, between, len_gt, matches.

    The operator registry pattern allows easy extension with custom operators.
    """

    def __init__(self):
        """Initialize the evaluator with default operators."""
        self._operators: dict[str, Callable] = {}
        self._register_default_operators()

    def _register_default_operators(self) -> None:
        """Register all default comparison operators."""
        # Existence checks
        self.register_operator("exists", self._op_exists)
        self.register_operator("not_exists", self._op_not_exists)

        # Equality checks
        self.register_operator("equals", self._op_equals)
        self.register_operator("not_equals", self._op_not_equals)

        # Comparison operators
        self.register_operator("gt", self._op_gt)
        self.register_operator("gte", self._op_gte)
        self.register_operator("lt", self._op_lt)
        self.register_operator("lte", self._op_lte)

        # Container/string operations
        self.register_operator("contains", self._op_contains)

        # Boolean checks
        self.register_operator("is_true", self._op_is_true)
        self.register_operator("is_false", self._op_is_false)

        # Range, size and pattern checks (added for node contracts in 0.3)
        self.register_operator("between", self._op_between)
        self.register_operator("len_gt", self._op_len_gt)
        self.register_operator("matches", self._op_matches)

    @property
    def operators(self) -> list[str]:
        """The registered operator names."""
        return sorted(self._operators)

    def register_operator(self, name: str, func: Callable) -> None:
        """
        Register a custom operator.

        Args:
            name: Operator name (e.g., "custom_check")
            func: Callable that takes (blackboard, key, value) and returns bool
        """
        self._operators[name] = func

    def evaluate(self, blackboard: Blackboard, condition: dict) -> bool:
        """
        Evaluate a condition against the blackboard.

        Args:
            blackboard: The blackboard to evaluate against
            condition: Condition dictionary with structure:
                {
                    "op": "operator_name",
                    "key": "blackboard_key",
                    "value": optional_comparison_value
                }

        Returns:
            True if condition is satisfied, False otherwise

        Raises:
            ValueError: If condition structure is invalid or operator unknown
        """
        # Validate condition structure
        if not isinstance(condition, dict):
            raise ValueError(  # noqa: TRY004  callers expect ValueError
                f"Condition must be a dictionary, got {type(condition)}"
            )

        if "op" not in condition:
            raise ValueError("Condition must have 'op' field")

        if "key" not in condition:
            raise ValueError("Condition must have 'key' field")

        op = condition["op"]
        key = condition["key"]
        value = condition.get("value", None)
        # A CONDITION value is compared as written, never resolved; a planner
        # that escapes it the way it escapes ACTION params means the same text.
        if is_literal(value):
            value = value[LITERAL]

        # Validate operator exists
        if op not in self._operators:
            available_ops = ", ".join(sorted(self._operators.keys()))
            raise ValueError(
                f"Unknown operator '{op}'. Available operators: {available_ops}"
            )

        # Execute operator
        try:
            return self._operators[op](blackboard, key, value)
        except Exception as e:  # noqa: BLE001  re-raised with the operator and key
            raise ValueError(
                f"Error evaluating condition with operator '{op}' on key '{key}': {e!s}"
            )

    # ========================================================================
    # Operator Implementations
    # ========================================================================

    def _op_exists(self, blackboard: Blackboard, key: str, value: Any) -> bool:
        """Check if key exists in blackboard and is not None."""
        return blackboard.has(key) and blackboard.get(key) is not None

    def _op_not_exists(self, blackboard: Blackboard, key: str, value: Any) -> bool:
        """Check if key does not exist or is None."""
        return not blackboard.has(key) or blackboard.get(key) is None

    def _op_equals(self, blackboard: Blackboard, key: str, value: Any) -> bool:
        """Check if blackboard[key] == value."""
        if not blackboard.has(key):
            return False
        return blackboard.get(key) == value

    def _op_not_equals(self, blackboard: Blackboard, key: str, value: Any) -> bool:
        """Check if blackboard[key] != value."""
        if not blackboard.has(key):
            return True  # Missing key is "not equal" to any value
        return blackboard.get(key) != value

    def _op_gt(self, blackboard: Blackboard, key: str, value: Any) -> bool:
        """Check if blackboard[key] > value."""
        if not blackboard.has(key):
            return False

        bb_value = blackboard.get(key)

        # Type checking for numeric comparison
        if not self._is_numeric(bb_value) or not self._is_numeric(value):
            raise TypeError(
                f"Operator 'gt' requires numeric values. Got {type(bb_value)} and {type(value)}"
            )

        return bb_value > value

    def _op_gte(self, blackboard: Blackboard, key: str, value: Any) -> bool:
        """Check if blackboard[key] >= value."""
        if not blackboard.has(key):
            return False

        bb_value = blackboard.get(key)

        if not self._is_numeric(bb_value) or not self._is_numeric(value):
            raise TypeError(
                f"Operator 'gte' requires numeric values. Got {type(bb_value)} and {type(value)}"
            )

        return bb_value >= value

    def _op_lt(self, blackboard: Blackboard, key: str, value: Any) -> bool:
        """Check if blackboard[key] < value."""
        if not blackboard.has(key):
            return False

        bb_value = blackboard.get(key)

        if not self._is_numeric(bb_value) or not self._is_numeric(value):
            raise TypeError(
                f"Operator 'lt' requires numeric values. Got {type(bb_value)} and {type(value)}"
            )

        return bb_value < value

    def _op_lte(self, blackboard: Blackboard, key: str, value: Any) -> bool:
        """Check if blackboard[key] <= value."""
        if not blackboard.has(key):
            return False

        bb_value = blackboard.get(key)

        if not self._is_numeric(bb_value) or not self._is_numeric(value):
            raise TypeError(
                f"Operator 'lte' requires numeric values. Got {type(bb_value)} and {type(value)}"
            )

        return bb_value <= value

    def _op_contains(self, blackboard: Blackboard, key: str, value: Any) -> bool:
        """
        Check if value is contained in blackboard[key].

        Works for strings (substring) and lists (membership).
        """
        if not blackboard.has(key):
            return False

        bb_value = blackboard.get(key)

        # Handle None
        if bb_value is None:
            return False

        # Check if container type
        if not isinstance(bb_value, (str, list, tuple, set, dict)):
            raise TypeError(
                f"Operator 'contains' requires container type (str, list, tuple, set, dict). "
                f"Got {type(bb_value)}"
            )

        return value in bb_value

    def _op_is_true(self, blackboard: Blackboard, key: str, value: Any) -> bool:
        """Check if blackboard[key] is truthy (bool(value) == True)."""
        if not blackboard.has(key):
            return False

        bb_value = blackboard.get(key)
        return bool(bb_value)

    def _op_is_false(self, blackboard: Blackboard, key: str, value: Any) -> bool:
        """Check if blackboard[key] is falsy (bool(value) == False)."""
        if not blackboard.has(key):
            return True  # Missing key is considered "false"

        bb_value = blackboard.get(key)
        return not bool(bb_value)

    def _op_between(self, blackboard: Blackboard, key: str, value: Any) -> bool:
        """Check if value[0] <= blackboard[key] <= value[1] (both ends included)."""
        if not blackboard.has(key):
            return False
        if not isinstance(value, (list, tuple)) or len(value) != 2 or not all(
                self._is_numeric(v) for v in value):
            raise TypeError(f"Operator 'between' requires a value [low, high] of numbers. Got {value!r}")
        bb_value = blackboard.get(key)
        if not self._is_numeric(bb_value):
            raise TypeError(f"Operator 'between' requires a numeric key. Got {type(bb_value)}")
        return value[0] <= bb_value <= value[1]

    def _op_len_gt(self, blackboard: Blackboard, key: str, value: Any) -> bool:
        """Check if len(blackboard[key]) > value. A missing key or None fails."""
        if not blackboard.has(key):
            return False
        if not self._is_numeric(value):
            raise TypeError(f"Operator 'len_gt' requires a numeric value. Got {type(value)}")
        bb_value = blackboard.get(key)
        if bb_value is None:
            return False
        if not hasattr(bb_value, "__len__"):
            raise TypeError(f"Operator 'len_gt' requires a sized value. Got {type(bb_value)}")
        return len(bb_value) > value

    def _op_matches(self, blackboard: Blackboard, key: str, value: Any) -> bool:
        """Check if the regular expression `value` is found in the string blackboard[key]."""
        if not blackboard.has(key):
            return False
        if not isinstance(value, str):
            raise TypeError(f"Operator 'matches' requires a pattern string. Got {type(value)}")
        bb_value = blackboard.get(key)
        if bb_value is None:
            return False
        if not isinstance(bb_value, str):
            raise TypeError(f"Operator 'matches' requires a string key. Got {type(bb_value)}")
        return re.search(value, bb_value) is not None

    # ========================================================================
    # Helper Methods
    # ========================================================================

    @staticmethod
    def _is_numeric(value: Any) -> bool:
        """Check if value is numeric (int or float)."""
        return isinstance(value, (int, float)) and not isinstance(value, bool)


# Global singleton evaluator instance (can be extended with custom operators)
_default_evaluator = ConditionEvaluator()


def get_evaluator() -> ConditionEvaluator:
    """
    Get the default condition evaluator instance.

    This singleton pattern allows global registration of custom operators.
    """
    return _default_evaluator

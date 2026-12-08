"""
Unit tests for ConditionNode and ConditionEvaluator.

Tests all operators, edge cases, error handling, and integration with blackboard.
"""

import pytest

from orchestree.blackboard import Blackboard
from orchestree.nodes.condition import ConditionNode
from orchestree.nodes.condition_evaluator import ConditionEvaluator
from orchestree.status import NodeStatus


class TestConditionEvaluator:
    """Test the ConditionEvaluator directly."""

    def setup_method(self):
        """Setup for each test."""
        self.evaluator = ConditionEvaluator()
        self.blackboard = Blackboard()

    # ========================================================================
    # Existence Operators
    # ========================================================================

    def test_exists_when_key_present(self):
        self.blackboard.set("test_key", "value")
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "exists", "key": "test_key"}
        )
        assert result is True

    def test_exists_when_key_missing(self):
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "exists", "key": "missing_key"}
        )
        assert result is False

    def test_exists_when_value_is_none(self):
        self.blackboard.set("test_key", None)
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "exists", "key": "test_key"}
        )
        assert result is False  # None is treated as non-existent

    def test_not_exists_when_key_missing(self):
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "not_exists", "key": "missing_key"}
        )
        assert result is True

    def test_not_exists_when_key_present(self):
        self.blackboard.set("test_key", "value")
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "not_exists", "key": "test_key"}
        )
        assert result is False

    # ========================================================================
    # Equality Operators
    # ========================================================================

    def test_equals_matching_strings(self):
        self.blackboard.set("name", "Alice")
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "equals", "key": "name", "value": "Alice"}
        )
        assert result is True

    def test_equals_non_matching_strings(self):
        self.blackboard.set("name", "Alice")
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "equals", "key": "name", "value": "Bob"}
        )
        assert result is False

    def test_equals_matching_numbers(self):
        self.blackboard.set("count", 42)
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "equals", "key": "count", "value": 42}
        )
        assert result is True

    def test_equals_missing_key(self):
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "equals", "key": "missing", "value": "test"}
        )
        assert result is False

    def test_not_equals_different_values(self):
        self.blackboard.set("status", "pending")
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "not_equals", "key": "status", "value": "complete"}
        )
        assert result is True

    def test_not_equals_same_values(self):
        self.blackboard.set("status", "pending")
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "not_equals", "key": "status", "value": "pending"}
        )
        assert result is False

    # ========================================================================
    # Comparison Operators (Numeric)
    # ========================================================================

    def test_gt_greater_value(self):
        self.blackboard.set("score", 100)
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "gt", "key": "score", "value": 50}
        )
        assert result is True

    def test_gt_equal_value(self):
        self.blackboard.set("score", 50)
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "gt", "key": "score", "value": 50}
        )
        assert result is False

    def test_gt_lesser_value(self):
        self.blackboard.set("score", 30)
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "gt", "key": "score", "value": 50}
        )
        assert result is False

    def test_gte_greater_value(self):
        self.blackboard.set("score", 100)
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "gte", "key": "score", "value": 50}
        )
        assert result is True

    def test_gte_equal_value(self):
        self.blackboard.set("score", 50)
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "gte", "key": "score", "value": 50}
        )
        assert result is True

    def test_lt_lesser_value(self):
        self.blackboard.set("score", 30)
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "lt", "key": "score", "value": 50}
        )
        assert result is True

    def test_lt_equal_value(self):
        self.blackboard.set("score", 50)
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "lt", "key": "score", "value": 50}
        )
        assert result is False

    def test_lte_lesser_value(self):
        self.blackboard.set("score", 30)
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "lte", "key": "score", "value": 50}
        )
        assert result is True

    def test_lte_equal_value(self):
        self.blackboard.set("score", 50)
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "lte", "key": "score", "value": 50}
        )
        assert result is True

    def test_comparison_with_floats(self):
        self.blackboard.set("temperature", 36.6)
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "gt", "key": "temperature", "value": 36.0}
        )
        assert result is True

    def test_comparison_non_numeric_raises_error(self):
        self.blackboard.set("name", "Alice")
        with pytest.raises(ValueError, match="requires numeric values"):
            self.evaluator.evaluate(
                self.blackboard,
                {"op": "gt", "key": "name", "value": "Bob"}
            )

    # ========================================================================
    # Contains Operator
    # ========================================================================

    def test_contains_string_substring(self):
        self.blackboard.set("message", "Hello World")
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "contains", "key": "message", "value": "World"}
        )
        assert result is True

    def test_contains_string_not_present(self):
        self.blackboard.set("message", "Hello World")
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "contains", "key": "message", "value": "Python"}
        )
        assert result is False

    def test_contains_list_member(self):
        self.blackboard.set("tags", ["python", "ai", "ml"])
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "contains", "key": "tags", "value": "ai"}
        )
        assert result is True

    def test_contains_list_non_member(self):
        self.blackboard.set("tags", ["python", "ai", "ml"])
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "contains", "key": "tags", "value": "java"}
        )
        assert result is False

    def test_contains_non_container_raises_error(self):
        self.blackboard.set("count", 42)
        with pytest.raises(ValueError, match="requires container type"):
            self.evaluator.evaluate(
                self.blackboard,
                {"op": "contains", "key": "count", "value": 4}
            )

    # ========================================================================
    # Boolean Operators
    # ========================================================================

    def test_is_true_with_true(self):
        self.blackboard.set("flag", True)
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "is_true", "key": "flag"}
        )
        assert result is True

    def test_is_true_with_false(self):
        self.blackboard.set("flag", False)
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "is_true", "key": "flag"}
        )
        assert result is False

    def test_is_true_with_truthy_value(self):
        self.blackboard.set("data", "some string")
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "is_true", "key": "data"}
        )
        assert result is True

    def test_is_true_with_falsy_value(self):
        self.blackboard.set("data", "")
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "is_true", "key": "data"}
        )
        assert result is False

    def test_is_false_with_false(self):
        self.blackboard.set("flag", False)
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "is_false", "key": "flag"}
        )
        assert result is True

    def test_is_false_with_missing_key(self):
        result = self.evaluator.evaluate(
            self.blackboard,
            {"op": "is_false", "key": "missing"}
        )
        assert result is True  # Missing is considered "false"

    # ========================================================================
    # Error Handling
    # ========================================================================

    def test_invalid_operator_raises_error(self):
        with pytest.raises(ValueError, match="Unknown operator"):
            self.evaluator.evaluate(
                self.blackboard,
                {"op": "invalid_op", "key": "test"}
            )

    def test_missing_op_field_raises_error(self):
        with pytest.raises(ValueError, match="must have 'op' field"):
            self.evaluator.evaluate(
                self.blackboard,
                {"key": "test"}
            )

    def test_missing_key_field_raises_error(self):
        with pytest.raises(ValueError, match="must have 'key' field"):
            self.evaluator.evaluate(
                self.blackboard,
                {"op": "exists"}
            )

    def test_non_dict_condition_raises_error(self):
        with pytest.raises(ValueError, match="must be a dictionary"):
            self.evaluator.evaluate(
                self.blackboard,
                "not a dict"
            )


class TestConditionNode:
    """Test the ConditionNode integration."""

    def setup_method(self):
        """Setup for each test."""
        self.blackboard = Blackboard()

    def test_condition_node_success(self):
        self.blackboard.set("ready", True)
        node = ConditionNode({"op": "is_true", "key": "ready"})
        status = node.tick(self.blackboard)
        assert status == NodeStatus.SUCCESS

    def test_condition_node_failure(self):
        self.blackboard.set("ready", False)
        node = ConditionNode({"op": "is_true", "key": "ready"})
        status = node.tick(self.blackboard)
        assert status == NodeStatus.FAILURE

    def test_condition_node_never_returns_running(self):
        """Condition nodes should never return RUNNING."""
        self.blackboard.set("status", "processing")
        node = ConditionNode({"op": "equals", "key": "status", "value": "complete"})
        status = node.tick(self.blackboard)
        assert status != NodeStatus.RUNNING
        assert status in (NodeStatus.SUCCESS, NodeStatus.FAILURE)

    def test_condition_node_custom_name(self):
        node = ConditionNode(
            {"op": "exists", "key": "data"},
            name="CheckDataExists"
        )
        assert node.name == "CheckDataExists"

    def test_condition_node_default_name(self):
        node = ConditionNode({"op": "exists", "key": "data"})
        assert node.name == "Condition"

    def test_condition_node_error_logged_to_blackboard(self):
        """Errors during evaluation should be logged to blackboard."""
        node = ConditionNode({"op": "invalid", "key": "test"})
        status = node.tick(self.blackboard)

        # Should fail gracefully
        assert status == NodeStatus.FAILURE

        # Error should be logged
        assert self.blackboard.has("_last_condition_error")
        error_msg = self.blackboard.get("_last_condition_error")
        assert "Unknown operator" in error_msg

    def test_condition_node_validation_at_init(self):
        """Invalid conditions should be caught at node creation."""
        with pytest.raises(ValueError):
            ConditionNode({"key": "test"})  # Missing 'op'

        with pytest.raises(ValueError):
            ConditionNode({"op": "exists"})  # Missing 'key'

    def test_condition_node_repr(self):
        """Test string representation."""
        node = ConditionNode(
            {"op": "equals", "key": "status", "value": "ready"},
            name="TestCond"
        )
        repr_str = repr(node)
        assert "TestCond" in repr_str
        assert "equals" in repr_str
        assert "status" in repr_str
        assert "ready" in repr_str

    def test_multiple_condition_evaluations(self):
        """Conditions should be re-evaluated on each tick."""
        node = ConditionNode({"op": "exists", "key": "data"})

        # First tick - key doesn't exist
        status1 = node.tick(self.blackboard)
        assert status1 == NodeStatus.FAILURE

        # Add the key
        self.blackboard.set("data", "value")

        # Second tick - key exists now
        status2 = node.tick(self.blackboard)
        assert status2 == NodeStatus.SUCCESS


class TestConditionOperatorRegistry:
    """Test the operator registry pattern for extensibility."""

    def test_custom_operator_registration(self):
        """Test that custom operators can be registered."""
        evaluator = ConditionEvaluator()
        blackboard = Blackboard()
        blackboard.set("count", 10)

        # Register a custom operator
        def is_even(bb, key, value):
            return bb.get(key) % 2 == 0

        evaluator.register_operator("is_even", is_even)

        # Use the custom operator
        result = evaluator.evaluate(
            blackboard,
            {"op": "is_even", "key": "count"}
        )
        assert result is True

    def test_custom_operator_override(self):
        """Test that default operators can be overridden."""
        evaluator = ConditionEvaluator()
        blackboard = Blackboard()
        blackboard.set("value", "test")

        # Override the 'exists' operator to always return True
        def always_true(bb, key, value):
            return True

        evaluator.register_operator("exists", always_true)

        result = evaluator.evaluate(
            blackboard,
            {"op": "exists", "key": "nonexistent"}
        )
        assert result is True

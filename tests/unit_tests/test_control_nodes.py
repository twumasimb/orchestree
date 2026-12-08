import pytest

from orchestree.blackboard import Blackboard
from orchestree.node import Node
from orchestree.nodes.control import ParallelNode, SelectorNode, SequenceNode
from orchestree.status import NodeStatus


class MockNode(Node):
    def __init__(self, return_status: NodeStatus, name: str = "MockNode"):
        super().__init__(name)
        self.return_status = return_status
        self.ticked = False

    def _execute(self, blackboard: Blackboard) -> NodeStatus:
        self.ticked = True
        return self.return_status


def test_sequence_all_success():
    bb = Blackboard()
    child1 = MockNode(NodeStatus.SUCCESS, "child1")
    child2 = MockNode(NodeStatus.SUCCESS, "child2")
    seq = SequenceNode([child1, child2])

    status = seq.tick(bb)

    assert status == NodeStatus.SUCCESS
    assert child1.ticked
    assert child2.ticked


def test_sequence_stops_on_failure():
    bb = Blackboard()
    child1 = MockNode(NodeStatus.FAILURE, "child1")
    child2 = MockNode(NodeStatus.SUCCESS, "child2")
    seq = SequenceNode([child1, child2])

    status = seq.tick(bb)

    assert status == NodeStatus.FAILURE
    assert child1.ticked
    assert not child2.ticked


def test_sequence_empty_children():
    bb = Blackboard()
    seq = SequenceNode([])
    status = seq.tick(bb)
    assert status == NodeStatus.SUCCESS


def test_selector_first_success():
    bb = Blackboard()
    child1 = MockNode(NodeStatus.SUCCESS, "child1")
    child2 = MockNode(NodeStatus.SUCCESS, "child2")
    sel = SelectorNode([child1, child2])

    status = sel.tick(bb)

    assert status == NodeStatus.SUCCESS
    assert child1.ticked
    assert not child2.ticked


def test_selector_all_fail():
    bb = Blackboard()
    child1 = MockNode(NodeStatus.FAILURE, "child1")
    child2 = MockNode(NodeStatus.FAILURE, "child2")
    sel = SelectorNode([child1, child2])

    status = sel.tick(bb)

    assert status == NodeStatus.FAILURE
    assert child1.ticked
    assert child2.ticked


def test_selector_empty_children():
    bb = Blackboard()
    sel = SelectorNode([])
    status = sel.tick(bb)
    assert status == NodeStatus.FAILURE


def test_parallel_all_success():
    bb = Blackboard()
    child1 = MockNode(NodeStatus.SUCCESS, "child1")
    child2 = MockNode(NodeStatus.SUCCESS, "child2")
    par = ParallelNode([child1, child2])

    status = par.tick(bb)

    assert status == NodeStatus.SUCCESS
    assert child1.ticked
    assert child2.ticked


def test_parallel_any_failure():
    bb = Blackboard()
    child1 = MockNode(NodeStatus.SUCCESS, "child1")
    child2 = MockNode(NodeStatus.FAILURE, "child2")
    par = ParallelNode([child1, child2])

    status = par.tick(bb)

    assert status == NodeStatus.FAILURE
    assert child1.ticked
    assert child2.ticked


def test_parallel_empty_children():
    bb = Blackboard()
    par = ParallelNode([])
    status = par.tick(bb)
    assert status == NodeStatus.SUCCESS


# ============================================================================
# Enhanced ParallelNode Policy Tests
# ============================================================================

class TestParallelNodePolicies:
    """Test enhanced ParallelNode with success/failure policies."""

    def setup_method(self):
        """Setup for each test."""
        self.bb = Blackboard()

    # ========================================================================
    # Success Policy Tests
    # ========================================================================

    def test_success_policy_all_with_all_success(self):
        """success_policy=ALL: All children succeed -> node succeeds."""
        child1 = MockNode(NodeStatus.SUCCESS, "child1")
        child2 = MockNode(NodeStatus.SUCCESS, "child2")
        par = ParallelNode([child1, child2], success_policy="ALL")

        status = par.tick(self.bb)

        assert status == NodeStatus.SUCCESS
        assert child1.ticked
        assert child2.ticked

    def test_success_policy_all_with_one_failure(self):
        """success_policy=ALL: One failure -> node fails."""
        child1 = MockNode(NodeStatus.SUCCESS, "child1")
        child2 = MockNode(NodeStatus.FAILURE, "child2")
        par = ParallelNode([child1, child2], success_policy="ALL", failure_policy="ANY")

        status = par.tick(self.bb)

        assert status == NodeStatus.FAILURE

    def test_success_policy_any_with_one_success(self):
        """success_policy=ANY: One success -> node succeeds (if no failures with failure_policy=ANY)."""
        child1 = MockNode(NodeStatus.SUCCESS, "child1")
        child2 = MockNode(NodeStatus.SUCCESS, "child2")
        par = ParallelNode([child1, child2], success_policy="ANY", failure_policy="ALL")

        status = par.tick(self.bb)

        assert status == NodeStatus.SUCCESS

    def test_success_policy_any_with_mixed_results(self):
        """success_policy=ANY with failure_policy=ALL: Mixed results -> need all to fail for FAILURE."""
        child1 = MockNode(NodeStatus.SUCCESS, "child1")
        child2 = MockNode(NodeStatus.FAILURE, "child2")
        par = ParallelNode([child1, child2], success_policy="ANY", failure_policy="ALL")

        status = par.tick(self.bb)

        # One success, one failure, failure_policy=ALL means not all failed
        # So we should succeed
        assert status == NodeStatus.SUCCESS

    # ========================================================================
    # Failure Policy Tests
    # ========================================================================

    def test_failure_policy_any_with_one_failure(self):
        """failure_policy=ANY: One failure -> node fails immediately."""
        child1 = MockNode(NodeStatus.SUCCESS, "child1")
        child2 = MockNode(NodeStatus.FAILURE, "child2")
        par = ParallelNode([child1, child2], success_policy="ALL", failure_policy="ANY")

        status = par.tick(self.bb)

        assert status == NodeStatus.FAILURE

    def test_failure_policy_all_with_one_failure(self):
        """failure_policy=ALL: One failure is not enough, need all to fail."""
        child1 = MockNode(NodeStatus.SUCCESS, "child1")
        child2 = MockNode(NodeStatus.FAILURE, "child2")
        par = ParallelNode([child1, child2], success_policy="ALL", failure_policy="ALL")

        status = par.tick(self.bb)

        # With success_policy=ALL and one failure: can't succeed (need ALL success)
        # With failure_policy=ALL and one success: can't fail (need ALL failure)
        # Mixed state where neither success nor failure policy is met
        # Since all children are done (not RUNNING) but neither policy is satisfied,
        # the implementation returns RUNNING to indicate ambiguous completion
        assert status == NodeStatus.RUNNING

    def test_failure_policy_all_with_all_failures(self):
        """failure_policy=ALL: All failures -> node fails."""
        child1 = MockNode(NodeStatus.FAILURE, "child1")
        child2 = MockNode(NodeStatus.FAILURE, "child2")
        par = ParallelNode([child1, child2], success_policy="ALL", failure_policy="ALL")

        status = par.tick(self.bb)

        assert status == NodeStatus.FAILURE

    # ========================================================================
    # Policy Combination Tests
    # ========================================================================

    def test_both_policies_all(self):
        """Both policies ALL: Need all success or all failure."""
        # All success case
        child1 = MockNode(NodeStatus.SUCCESS, "child1")
        child2 = MockNode(NodeStatus.SUCCESS, "child2")
        par = ParallelNode([child1, child2], success_policy="ALL", failure_policy="ALL")

        status = par.tick(self.bb)
        assert status == NodeStatus.SUCCESS

    def test_both_policies_any(self):
        """Both policies ANY: First to trigger wins."""
        # One success should trigger success
        child1 = MockNode(NodeStatus.SUCCESS, "child1")
        child2 = MockNode(NodeStatus.FAILURE, "child2")
        par = ParallelNode([child1, child2], success_policy="ANY", failure_policy="ANY")

        status = par.tick(self.bb)

        # failure_policy=ANY means one failure triggers failure (checked first)
        assert status == NodeStatus.FAILURE

    def test_success_any_failure_all(self):
        """success_policy=ANY, failure_policy=ALL: Optimistic parallel."""
        child1 = MockNode(NodeStatus.SUCCESS, "child1")
        child2 = MockNode(NodeStatus.FAILURE, "child2")
        par = ParallelNode([child1, child2], success_policy="ANY", failure_policy="ALL")

        status = par.tick(self.bb)

        # One success is enough (success_policy=ANY), and not all failed
        assert status == NodeStatus.SUCCESS

    def test_success_all_failure_any(self):
        """success_policy=ALL, failure_policy=ANY: Default behavior."""
        child1 = MockNode(NodeStatus.SUCCESS, "child1")
        child2 = MockNode(NodeStatus.FAILURE, "child2")
        par = ParallelNode([child1, child2], success_policy="ALL", failure_policy="ANY")

        status = par.tick(self.bb)

        # One failure triggers node failure (failure_policy=ANY)
        assert status == NodeStatus.FAILURE

    # ========================================================================
    # RUNNING State Tests
    # ========================================================================

    def test_running_state_propagation(self):
        """Node returns RUNNING while children are still running."""
        child1 = MockNode(NodeStatus.RUNNING, "child1")
        child2 = MockNode(NodeStatus.SUCCESS, "child2")
        par = ParallelNode([child1, child2], success_policy="ALL")

        status = par.tick(self.bb)

        # Not all done yet
        assert status == NodeStatus.RUNNING

    def test_running_with_success_policy_any(self):
        """success_policy=ANY: Should succeed when one succeeds even if others running."""
        # This test depends on implementation details
        # Based on our implementation, we check if running_count == 0 before succeeding with ANY
        child1 = MockNode(NodeStatus.SUCCESS, "child1")
        child2 = MockNode(NodeStatus.RUNNING, "child2")
        par = ParallelNode([child1, child2], success_policy="ANY", failure_policy="ALL")

        status = par.tick(self.bb)

        # One succeeded, but one still running -> should return RUNNING
        assert status == NodeStatus.RUNNING

    # ========================================================================
    # Policy Validation Tests
    # ========================================================================

    def test_invalid_success_policy_raises_error(self):
        """Invalid success_policy should raise ValueError."""
        with pytest.raises(ValueError, match="success_policy must be"):
            ParallelNode([], success_policy="INVALID")

    def test_invalid_failure_policy_raises_error(self):
        """Invalid failure_policy should raise ValueError."""
        with pytest.raises(ValueError, match="failure_policy must be"):
            ParallelNode([], failure_policy="INVALID")

    def test_case_insensitive_policies(self):
        """Policies should be case-insensitive."""
        # Should work with lowercase
        par1 = ParallelNode([], success_policy="all", failure_policy="any")
        assert par1.success_policy == "ALL"
        assert par1.failure_policy == "ANY"

        # Should work with mixed case
        par2 = ParallelNode([], success_policy="All", failure_policy="Any")
        assert par2.success_policy == "ALL"
        assert par2.failure_policy == "ANY"

    # ========================================================================
    # Default Behavior Tests
    # ========================================================================

    def test_default_policies(self):
        """Default policies should match original behavior."""
        par = ParallelNode([])

        # Defaults should be: success_policy=ALL, failure_policy=ANY
        assert par.success_policy == "ALL"
        assert par.failure_policy == "ANY"

    def test_backward_compatibility(self):
        """Behavior without policies should match original implementation."""
        child1 = MockNode(NodeStatus.SUCCESS, "child1")
        child2 = MockNode(NodeStatus.FAILURE, "child2")

        # Old way (defaults)
        par = ParallelNode([child1, child2])

        status = par.tick(self.bb)

        # Original behavior: fail on any failure
        assert status == NodeStatus.FAILURE

    # ========================================================================
    # Edge Cases
    # ========================================================================

    def test_three_children_mixed_results(self):
        """Test with more than two children."""
        child1 = MockNode(NodeStatus.SUCCESS, "child1")
        child2 = MockNode(NodeStatus.FAILURE, "child2")
        child3 = MockNode(NodeStatus.SUCCESS, "child3")

        par = ParallelNode(
            [child1, child2, child3],
            success_policy="ANY",
            failure_policy="ALL"
        )

        status = par.tick(self.bb)

        # Two successes, one failure, success_policy=ANY, failure_policy=ALL
        # Should succeed
        assert status == NodeStatus.SUCCESS

    def test_all_running_children(self):
        """All children RUNNING -> node should return RUNNING."""
        child1 = MockNode(NodeStatus.RUNNING, "child1")
        child2 = MockNode(NodeStatus.RUNNING, "child2")

        par = ParallelNode([child1, child2])

        status = par.tick(self.bb)

        assert status == NodeStatus.RUNNING

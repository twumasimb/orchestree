
from ..blackboard import Blackboard
from ..node import Node
from ..status import NodeStatus


class SequenceNode(Node):
    def __init__(self, children: list[Node], name: str = "Sequence"):
        super().__init__(name)
        self.children = children
        self._current_index = 0

    def _execute(self, blackboard: Blackboard) -> NodeStatus:
        if not self.children:
            return NodeStatus.SUCCESS

        while self._current_index < len(self.children):
            child = self.children[self._current_index]
            status = child.tick(blackboard)

            if status == NodeStatus.FAILURE:
                self.reset()
                return NodeStatus.FAILURE
            elif status == NodeStatus.RUNNING:
                return NodeStatus.RUNNING

            self._current_index += 1

        self.reset()
        return NodeStatus.SUCCESS

    def reset(self):
        self._current_index = 0
        super().reset()

    def get_children(self) -> list[Node]:
        return self.children


class SelectorNode(Node):
    def __init__(self, children: list[Node], name: str = "Selector"):
        super().__init__(name)
        self.children = children
        self._current_index = 0

    def _execute(self, blackboard: Blackboard) -> NodeStatus:
        if not self.children:
            return NodeStatus.FAILURE

        while self._current_index < len(self.children):
            child = self.children[self._current_index]
            status = child.tick(blackboard)

            if status == NodeStatus.SUCCESS:
                self.reset()
                return NodeStatus.SUCCESS
            elif status == NodeStatus.RUNNING:
                return NodeStatus.RUNNING

            self._current_index += 1

        self.reset()
        return NodeStatus.FAILURE

    def reset(self):
        self._current_index = 0
        super().reset()

    def get_children(self) -> list[Node]:
        return self.children


class ParallelNode(Node):
    """
    Executes multiple children concurrently.

    Policies control when the parallel node succeeds or fails:
    - success_policy: "ALL" (all must succeed) or "ANY" (any one success is enough)
    - failure_policy: "ALL" (all must fail) or "ANY" (any one failure triggers failure)

    Default behavior matches original implementation: success_policy="ALL", failure_policy="ANY"
    """

    def __init__(
        self,
        children: list[Node],
        success_policy: str = "ALL",
        failure_policy: str = "ANY",
        name: str = "Parallel"
    ):
        """
        Initialize a parallel node with configurable policies.

        Args:
            children: List of child nodes to execute in parallel
            success_policy: "ALL" (all must succeed) or "ANY" (one success is enough)
            failure_policy: "ALL" (all must fail) or "ANY" (one failure triggers failure)
            name: Node name for debugging

        Raises:
            ValueError: If policy values are invalid
        """
        super().__init__(name)
        self.children = children
        self._statuses = {}

        # Validate and store policies
        self.success_policy = self._validate_policy(success_policy, "success_policy")
        self.failure_policy = self._validate_policy(failure_policy, "failure_policy")

    def _validate_policy(self, policy: str, policy_name: str) -> str:
        """Validate that policy is either ALL or ANY."""
        policy_upper = policy.upper()
        if policy_upper not in ("ALL", "ANY"):
            raise ValueError(
                f"{policy_name} must be 'ALL' or 'ANY', got '{policy}'"
            )
        return policy_upper

    def _execute(self, blackboard: Blackboard) -> NodeStatus:
        if not self.children:
            return NodeStatus.SUCCESS

        # Track child completion status
        success_count = 0
        failure_count = 0
        running_count = 0
        total_children = len(self.children)

        # Tick all children and collect statuses
        for i, child in enumerate(self.children):
            # Only tick if not already completed
            if i not in self._statuses or self._statuses[i] == NodeStatus.RUNNING:
                status = child.tick(blackboard)
                self._statuses[i] = status
            else:
                status = self._statuses[i]

            # Count statuses
            if status == NodeStatus.SUCCESS:
                success_count += 1
            elif status == NodeStatus.FAILURE:
                failure_count += 1
            elif status == NodeStatus.RUNNING:
                running_count += 1

        # Check failure policy first (fail-fast optimization)
        if self.failure_policy == "ANY" and failure_count > 0:
            # Any failure triggers node failure
            self.reset()
            return NodeStatus.FAILURE
        elif self.failure_policy == "ALL" and failure_count == total_children:
            # All children must fail for node to fail
            self.reset()
            return NodeStatus.FAILURE

        # Check success policy
        if self.success_policy == "ALL" and success_count == total_children:
            # All children must succeed for node to succeed
            self.reset()
            return NodeStatus.SUCCESS
        elif self.success_policy == "ANY" and success_count > 0 and running_count == 0:
            # Any success triggers node success once no child is still running.
            self.reset()
            return NodeStatus.SUCCESS

        # Still have children running
        return NodeStatus.RUNNING

    def reset(self):
        self._statuses = {}
        super().reset()

    def get_children(self) -> list[Node]:
        return self.children

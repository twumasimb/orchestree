import time
from typing import TYPE_CHECKING, Optional

from ..blackboard import Blackboard
from ..node import Node
from ..status import NodeStatus

if TYPE_CHECKING:
    from orchestree.runlog import OrchestratorLogger


class ExecutionEngine:
    def __init__(self, timeout: int = 300):
        self.timeout = timeout

    def execute(
        self,
        root: Node,
        blackboard: Blackboard,
        logger: Optional["OrchestratorLogger"] = None
    ) -> tuple[NodeStatus, list[dict]]:
        """Execute behavior tree starting from root node.

        Args:
            root: Root node of the behavior tree
            blackboard: Shared blackboard for state management
            logger: Optional logger for detailed logging

        Returns:
            Tuple of (final status, execution trace)
        """
        if logger:
            logger.info(
                event_type="tree_execution_started",
                message="Starting behavior tree execution",
                data={
                    "root_type": root.__class__.__name__,
                    "timeout": self.timeout
                }
            )

        start_time = time.time()
        status = root.tick(blackboard)
        duration = time.time() - start_time

        trace = blackboard.get_trace()

        if logger:
            logger.info(
                event_type="tree_execution_completed",
                message=f"Behavior tree execution completed with status: {status.value}",
                data={
                    "status": status.value,
                    "duration": duration,
                    "nodes_executed": len(trace)
                }
            )

        return status, trace

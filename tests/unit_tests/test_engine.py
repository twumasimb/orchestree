from orchestree.blackboard import Blackboard
from orchestree.node import Node
from orchestree.runtime.engine import ExecutionEngine
from orchestree.status import NodeStatus


class MockNode(Node):
    def __init__(self, return_status: NodeStatus, delay: float = 0):
        super().__init__("MockNode")
        self.return_status = return_status
        self.delay = delay

    def _execute(self, blackboard: Blackboard) -> NodeStatus:
        import time
        if self.delay > 0:
            time.sleep(self.delay)
        return self.return_status


def test_engine_execute_success():
    bb = Blackboard()
    node = MockNode(NodeStatus.SUCCESS)
    engine = ExecutionEngine(timeout=10)

    status, trace = engine.execute(node, bb)

    assert status == NodeStatus.SUCCESS
    assert len(trace) == 1
    assert trace[0]["node"] == "MockNode"
    assert trace[0]["status"] == "success"


def test_engine_execute_failure():
    bb = Blackboard()
    node = MockNode(NodeStatus.FAILURE)
    engine = ExecutionEngine(timeout=10)

    status, trace = engine.execute(node, bb)

    assert status == NodeStatus.FAILURE
    assert len(trace) == 1
    assert trace[0]["status"] == "failure"


def test_engine_trace_includes_duration():
    bb = Blackboard()
    node = MockNode(NodeStatus.SUCCESS)
    engine = ExecutionEngine(timeout=10)

    _status, trace = engine.execute(node, bb)

    assert "duration" in trace[0]
    assert trace[0]["duration"] >= 0


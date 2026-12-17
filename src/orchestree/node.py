import time
from abc import ABC, abstractmethod

from .blackboard import Blackboard
from .status import NodeStatus


class Node(ABC):
    def __init__(self, name: str | None = None):
        self.name = name or self.__class__.__name__
        self._state = {}
        self._details = None
        # How this node last finished and where in the run (the blackboard's
        # sequence number of its trace entry); recovery uses them to find the
        # failure that stopped the tree.
        self.last_status: NodeStatus | None = None
        self.last_seq: int | None = None
        # The tree JSON this node was parsed from, when it came from the parser.
        self.spec: dict | None = None

    def tick(self, blackboard: Blackboard) -> NodeStatus:
        start = time.time()
        self._details = None
        status = self._execute(blackboard)
        duration = time.time() - start
        blackboard.log_trace(self.name, self.__class__.__name__, status.value, duration,
                             details=self._details)
        self.last_status = status
        self.last_seq = getattr(blackboard, "_seq", None)
        return status

    @abstractmethod
    def _execute(self, blackboard: Blackboard) -> NodeStatus:
        pass

    def reset(self) -> None:
        self._state = {}

    def get_children(self) -> list["Node"]:
        return []

    def __repr__(self):
        return f"{self.__class__.__name__}(name={self.name})"

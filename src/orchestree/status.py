from enum import Enum


class NodeStatus(Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    RUNNING = "running"

    def __bool__(self):
        return self == NodeStatus.SUCCESS


class NodeType(Enum):
    SEQUENCE = "SEQUENCE"
    SELECTOR = "SELECTOR"
    PARALLEL = "PARALLEL"
    ACTION = "ACTION"
    CONDITION = "CONDITION"

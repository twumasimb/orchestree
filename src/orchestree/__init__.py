"""LLM-powered workflow orchestration using behavior trees."""

from importlib.metadata import PackageNotFoundError, version

from .agent import Agent
from .exemplars import Exemplar
from .orchestrator import Orchestrator
from .planning.validator import PlanValidator, ValidationReport
from .result import ExecutionResult
from .status import NodeStatus
from .tool import Tool, tool

try:
    __version__ = version("orchestree")
except PackageNotFoundError:
    __version__ = "0.2.0"

__all__ = [
    "Agent",
    "ExecutionResult",
    "Exemplar",
    "NodeStatus",
    "Orchestrator",
    "PlanValidator",
    "Tool",
    "ValidationReport",
    "tool",
]

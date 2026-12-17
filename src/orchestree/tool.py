import inspect
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Tool:
    name: str
    description: str
    handler: Callable
    signature: dict
    # Output schema: a JSON-like skeleton with type-string leaves, a single type
    # string, or None (unknown). See schema.py.
    returns: Any = field(default=None)
    # Result statuses that mean the tool did not do its job (for example
    # "insufficient_evidence" or "not_found"). When a dict result carries one of
    # them under status_key, its ACTION node writes the result and returns
    # FAILURE, so a SELECTOR moves on to its next child. Empty: never.
    failure_statuses: frozenset = field(default_factory=frozenset)
    status_key: str = "status"
    # Checks on each call, written by the tool's author: callables
    # check(params, result, blackboard) -> None when the call is usable, or a
    # reason (str) when it is not. params are the arguments the tool actually
    # received. A check that returns a reason, returns False or raises fails
    # its ACTION node after the result is written. Empty: no checks.
    checks: tuple = field(default_factory=tuple)

    def __post_init__(self):
        self.failure_statuses = frozenset(self.failure_statuses or ())
        self.checks = tuple(self.checks or ())
        for check in self.checks:
            if not callable(check):
                raise ValueError(  # noqa: TRY004  @tool's contract is ValueError
                    f"Tool {self.name}: each check must be callable, got {check!r}")

    def failed_status(self, result: Any) -> str | None:
        """The declared failure status that result carries, or None."""
        if not self.failure_statuses or not isinstance(result, dict):
            return None
        status = result.get(self.status_key)
        return status if isinstance(status, str) and status in self.failure_statuses else None

    def __call__(self, **kwargs):
        from . import usage
        with usage.in_tool(self.name):
            return self.handler(**kwargs)


def tool(description: str, returns: Any = None,
         failure_statuses: Iterable[str] | None = None, status_key: str = "status",
         checks: Iterable[Callable] | None = None) -> Callable:
    """
    Decorator to create a tool from a function.

    Args:
        description: Human-readable description of what the tool does
        returns: Optional output schema. The composer shows it to the planner and
            the plan validator checks dotted references against it. None (the
            default) means unknown: those checks are skipped for this tool.
        failure_statuses: Optional statuses that mean the tool failed even though
            it returned. A dict result whose status_key holds one of them makes
            its ACTION node return FAILURE after writing the result, so a
            SELECTOR tries its next child. The planner sees them on the tool card.
        status_key: The result key that holds the status. Default "status".
        checks: Optional functions run on every call after the result is
            written: check(params, result, blackboard) -> None if the call is
            usable, else a short reason. params holds the arguments the tool
            received. A reason, False or an exception fails the node; every
            check runs and is reported in the node's trace (details["checks"])
            and in ExecutionResult.verification. The planner does not see them.

    Returns:
        Decorated function as a Tool object

    Example:
        ```python
        @tool(description="Adds two numbers together")
        def add(a: int, b: int) -> int:
            return a + b
        ```

        With a check on the arguments actually used:
        ```python
        def both_ends(params, result, blackboard):
            if (params.get("start") is None) != (params.get("end") is None):
                return "the window has only one end"

        @tool(description="Describe a window of the video", checks=[both_ends])
        def inspect(video: str, start: float | None = None, end: float | None = None) -> dict: ...
        ```
    """
    def decorator(func: Callable) -> Tool:
        if not callable(func):
            raise ValueError(  # noqa: TRY004  @tool's contract is ValueError
                f"Tool must be callable, got {type(func)}"
            )

        if not description or not description.strip():
            raise ValueError("Tool description cannot be empty")

        name = func.__name__
        sig = inspect.signature(func)
        signature = {
            param_name: param.annotation
            for param_name, param in sig.parameters.items()
        }

        tool_obj = Tool(
            name=name,
            description=description.strip(),
            handler=func,
            signature=signature,
            returns=returns,
            failure_statuses=frozenset(failure_statuses or ()),
            status_key=status_key,
            checks=tuple(checks or ()),
        )

        return tool_obj

    return decorator

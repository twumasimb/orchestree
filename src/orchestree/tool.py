import inspect
from collections.abc import Callable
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

    def __call__(self, **kwargs):
        from . import usage
        with usage.in_tool(self.name):
            return self.handler(**kwargs)


def tool(description: str, returns: Any = None) -> Callable:
    """
    Decorator to create a tool from a function.

    Args:
        description: Human-readable description of what the tool does
        returns: Optional output schema. The composer shows it to the planner and
            the plan validator checks dotted references against it. None (the
            default) means unknown: those checks are skipped for this tool.

    Returns:
        Decorated function as a Tool object

    Example:
        ```python
        @tool(description="Adds two numbers together")
        def add(a: int, b: int) -> int:
            return a + b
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
        )

        return tool_obj

    return decorator

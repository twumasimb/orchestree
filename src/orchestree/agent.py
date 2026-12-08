"""An agent is a tool whose handler is one LLM call."""

import inspect
import time
from typing import Any

from .llm import completion_text
from .tool import Tool


class Agent:
    """A tool the planner can call. The call is one LLM completion.

    ``description`` is the tool card the planner sees and the system message
    for that call. Leave ``model`` and ``api_key`` unset to use the
    ``Orchestrator`` that registers this agent.
    """

    def __init__(
        self,
        name: str,
        description: str,
        *,
        model: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.7,
        returns: Any = None,
    ):
        if not name or not str(name).strip():
            raise ValueError("Agent name cannot be empty")
        if not description or not str(description).strip():
            raise ValueError("Agent description cannot be empty")
        self.name = str(name).strip()
        self.description = str(description).strip()
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.returns = returns

    def to_tool(self, *, model: str, api_key: str | None) -> Tool:
        """Bind this agent to a model and return the tool the tree will call."""
        resolved_model = self.model or model
        if not resolved_model:
            raise ValueError(f"Agent {self.name!r} has no model")
        resolved_key = self.api_key if self.api_key is not None else api_key
        description = self.description
        temperature = self.temperature
        agent_name = self.name

        def agent_handler(task: str, context: dict[str, Any] | str | None = None) -> str:
            try:
                import litellm
            except ImportError as exc:
                raise ImportError(
                    "litellm is required for Agent tools. "
                    "Install it with: pip install litellm"
                ) from exc

            if context is None:
                context_items: dict[str, Any] = {}
            elif isinstance(context, dict):
                context_items = context
            else:
                context_items = {"info": str(context)}

            lines = [
                f"{key}: {value}"
                for key, value in context_items.items()
                if value is not None
            ]
            parts = []
            if lines:
                parts.extend(["Context from previous steps:", "\n".join(lines), ""])
            parts.append(f"Task: {task}")

            from . import usage
            started = time.monotonic()
            response = litellm.completion(
                model=resolved_model,
                messages=[
                    {"role": "system", "content": description},
                    {"role": "user", "content": "\n".join(parts)},
                ],
                temperature=temperature,
                api_key=resolved_key,
            )
            usage.from_litellm(f"agent:{agent_name}", resolved_model, response, started)
            return completion_text(response)

        signature = {
            param_name: param.annotation
            for param_name, param in inspect.signature(agent_handler).parameters.items()
        }
        return Tool(
            name=agent_name,
            description=description,
            handler=agent_handler,
            signature=signature,
            returns=self.returns,
        )

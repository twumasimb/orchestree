import inspect
import re
from typing import TypeGuard

from ..blackboard import Blackboard, describe_miss, resolve_path, split_path
from ..node import Node
from ..status import NodeStatus
from ..tool import Tool

_PATH_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*((\.[A-Za-z0-9_-]+)|(\[-?\d+\]))+$")
_MISSING = object()
LITERAL = "$literal"


class UnresolvedPath(KeyError):
    """A path parameter that does not resolve. Prints as its message: a plain
    KeyError prints the repr, which escaped every quote in the node's error."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


def is_literal(value) -> TypeGuard[dict]:
    """{"$literal": x} passes x through unresolved, even when x names a blackboard key.

    x is not resolved further, so a tool that must receive the one-key dict
    {"$literal": x} itself gets it from {"$literal": {"$literal": x}}.
    """
    return isinstance(value, dict) and len(value) == 1 and LITERAL in value


class ActionNode(Node):
    def __init__(
        self,
        tool: Tool,
        params: dict,
        output_key: str | None = None,
        name: str | None = None,
        strict_paths: bool = False
    ):
        """strict_paths: a string that is a path into an existing blackboard key
        ("hits.results.0") but does not resolve raises, naming what exists,
        instead of being passed on as a literal string. Off by default."""
        super().__init__(name or tool.name)
        self.tool = tool
        self.params = params
        self.output_key = output_key
        self.strict_paths = strict_paths
        # Only parameters without a default are auto-filled from same-named
        # blackboard keys. A default the planner left alone stays the default:
        # an unrelated key "k" must not change top_k(k=3).
        try:
            parameters = inspect.signature(tool.handler).parameters.values()
            self._auto_fill = [p.name for p in parameters if p.default is p.empty
                               and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
        except (TypeError, ValueError):
            self._auto_fill = list(tool.signature)

    def _resolve_path(self, blackboard: Blackboard, path_string: str):
        """
        Resolve a path like 'leave_timestamp.start_time', 'results.0.name',
        'results[-1].name' or 'results.length'.

        Returns the resolved value (which may be None), or _MISSING if it does
        not resolve. Uses the same resolver as Blackboard.get and CONDITION.
        """
        try:
            return resolve_path(blackboard._data, path_string)
        except KeyError:
            return _MISSING

    def _resolve_value(self, value, blackboard: Blackboard):
        """Recursively resolve blackboard references in values."""
        if is_literal(value):
            return value[LITERAL]
        if isinstance(value, str):
            # First try exact blackboard key match
            if blackboard.has(value):
                return blackboard.get(value)
            # Then try dot-notation path resolution
            if "." in value:
                resolved = self._resolve_path(blackboard, value)
                if resolved is not _MISSING:
                    return resolved
            if "." in value or "[" in value:
                # has() already resolved a bracket path that exists.
                self._raise_if_root_is_none(blackboard, value)
            if self.strict_paths and _PATH_RE.match(value):
                self._raise_unresolved(blackboard, value)
            # Try template variable interpolation {var_name}
            pattern = r'\{([^}]+)\}'
            matches = re.findall(pattern, value)
            if matches:
                result = value
                for var_name in matches:
                    if blackboard.has(var_name):
                        resolved = blackboard.get(var_name)
                    elif "." in var_name or "[" in var_name:
                        resolved = self._resolve_path(blackboard, var_name)
                        if resolved is _MISSING:
                            # "{order.customer}" fails like the bare path does.
                            self._raise_if_root_is_none(blackboard, var_name.strip())
                            resolved = None
                    else:
                        resolved = None
                    if resolved is None and self.strict_paths and _PATH_RE.match(var_name.strip()):
                        self._raise_unresolved(blackboard, var_name.strip())
                    if resolved is not None:
                        result = result.replace(f"{{{var_name}}}", str(resolved))
                return result
            # Fall back to literal string
            return value
        elif isinstance(value, dict):
            return {k: self._resolve_value(v, blackboard) for k, v in value.items()}
        elif isinstance(value, list):
            return [self._resolve_value(item, blackboard) for item in value]
        else:
            return value

    @staticmethod
    def _raise_if_root_is_none(blackboard: Blackboard, path: str) -> None:
        """A path into a key whose value is None is never a literal.

        lookup -> None, then 'order.customer': passing that text on as a name
        gave the next tool a wrong input without any error. Text that only
        looks like such a path ('note.txt' while a key 'note' is None) fails
        too; the message says how to pass it as text.
        """
        if not _PATH_RE.match(path):
            return
        data = blackboard.to_dict()
        root = split_path(path)[0]
        if isinstance(root, str) and root in data and data[root] is None:
            raise UnresolvedPath(f"'{path}' does not resolve: '{root}' is None (the step that wrote "
                           f"it found nothing). If '{path}' is meant as text, write "
                           f"{{\"{LITERAL}\": \"{path}\"}}")

    @staticmethod
    def _raise_unresolved(blackboard: Blackboard, path: str) -> None:
        """Raise for a path whose root is on the blackboard but which does not resolve.

        A path whose root is not a blackboard key stays a literal ("e.g." or
        "v1.2" in a query are text, not references).
        """
        try:
            root = split_path(path)[0]
        except ValueError:
            return
        if not blackboard.has(root) and root not in blackboard.to_dict():
            return
        miss = describe_miss(blackboard.to_dict(), path)
        raise UnresolvedPath(f"'{path}' does not resolve on the blackboard: no "
                             f"'{miss.get('missing')}'; available there: {miss.get('available')}")

    def _execute(self, blackboard: Blackboard) -> NodeStatus:
        try:
            kwargs = {}

            for param_name in self._auto_fill:
                if blackboard.has(param_name):
                    kwargs[param_name] = blackboard.get(param_name)

            # Update with params, resolving blackboard references recursively
            for key, value in self.params.items():
                kwargs[key] = self._resolve_value(value, blackboard)

            result = self.tool(**kwargs)

            if self.output_key:
                blackboard.set(self.output_key, result, source=self.name)
            else:
                result_key = f"{self.tool.name}_result"
                blackboard.set(result_key, result, source=self.name)

            self._details = {"tool": self.tool.name, "output_key": self.output_key}
            return NodeStatus.SUCCESS

        except Exception as e:  # noqa: BLE001  a tool error fails this node
            blackboard.set("error", str(e), source=self.name)
            self._details = {"tool": self.tool.name, "output_key": self.output_key,
                             "error": str(e), "error_type": type(e).__name__}
            return NodeStatus.FAILURE

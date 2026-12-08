import re
from collections.abc import Callable
from datetime import datetime
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from orchestree.runlog import OrchestratorLogger


_MISSING = object()
_SEGMENT_RE = re.compile(r"^([^\[\]]*)((?:\[-?\d+\])*)$")
_INDEX_RE = re.compile(r"\[(-?\d+)\]")


def split_path(path: str) -> list:
    """Split a blackboard path into its steps.

    "a.b.0.c" -> ["a", "b", "0", "c"]; "a[0].b[-1]" -> ["a", 0, "b", -1].
    Bracketed indices become ints; dotted parts stay strings, since "0" may be
    a dict key as well as a list index. Raises ValueError on malformed paths.
    """
    if not isinstance(path, str) or not path:
        raise ValueError(f"Invalid blackboard path: {path!r}")
    steps: list = []
    for segment in path.split("."):
        match = _SEGMENT_RE.match(segment)
        if match is None or (not match.group(1) and not match.group(2)):
            raise ValueError(f"Invalid blackboard path: {path!r}")
        if match.group(1):
            steps.append(match.group(1))
        steps.extend(int(i) for i in _INDEX_RE.findall(match.group(2)))
    return steps


def step_into(current: Any, step) -> Any:
    """One path step. Returns _MISSING when the step does not apply.

    dict: the key (an int step also tries its string form).
    list/tuple: an int or a (possibly negative) integer string indexes it.
    "length" on a list, tuple, str or a dict without that key: len().
    """
    if isinstance(current, dict):
        if step in current:
            return current[step]
        if isinstance(step, int) and str(step) in current:
            return current[str(step)]
        if step == "length":
            return len(current)
        return _MISSING
    if isinstance(current, (list, tuple)):
        index = step
        if isinstance(step, str):
            if step == "length":
                return len(current)
            if not re.fullmatch(r"-?\d+", step):
                return _MISSING
            index = int(step)
        if isinstance(index, int) and -len(current) <= index < len(current):
            return current[index]
        return _MISSING
    if isinstance(current, str) and step == "length":
        return len(current)
    return _MISSING


def describe_miss(data: dict[str, Any], path: str) -> dict:
    """Why `path` does not resolve: the first missing step and what exists there.

    {"missing": "hits.results", "available": ["candidates", "status"]}, or for
    an absent root {"missing": "hits", "available": <top-level keys>}.
    """
    try:
        steps = split_path(path)
    except ValueError:
        return {"missing": path, "available": sorted(map(str, data))}
    root = steps[0]
    if not isinstance(root, str) or root not in data:
        return {"missing": str(root), "available": sorted(map(str, data))}
    current, walked = data[root], [root]
    for step in steps[1:]:
        nxt = step_into(current, step)
        if nxt is _MISSING:
            if isinstance(current, dict):
                available = sorted(map(str, current.keys()))
            elif isinstance(current, (list, tuple)):
                available = f"list of length {len(current)}"
            else:
                available = type(current).__name__
            return {"missing": ".".join(str(s) for s in walked + [step]), "available": available}
        current, walked = nxt, walked + [step]
    return {}


def resolve_path(data: dict[str, Any], path: str) -> Any:
    """Resolve `path` against a blackboard-shaped dict. Raises KeyError if it does not resolve.

    The one resolver used by Blackboard.get, ActionNode parameter binding and
    CONDITION evaluation, so a path that works in one place works in all of
    them. Exact keys take precedence over paths (a key may itself contain dots).
    """
    if path in data:
        return data[path]
    try:
        steps = split_path(path)
    except ValueError:
        raise KeyError(f"Key '{path}' not found in blackboard")
    root = steps[0]
    if not isinstance(root, str) or root not in data:
        raise KeyError(f"Key '{path}' not found in blackboard")
    current = data[root]
    for step in steps[1:]:
        current = step_into(current, step)
        if current is _MISSING:
            raise KeyError(f"Key '{path}' not found in blackboard")
    return current


class Blackboard:
    def __init__(
        self,
        on_trace: Callable | None = None,
        on_set: Callable | None = None,
        logger: Optional["OrchestratorLogger"] = None
    ):
        """Initialize Blackboard for shared state management.

        Args:
            on_trace: Optional callback for trace events
            on_set: Optional callback for set operations
            logger: Optional logger for detailed logging
        """
        self._data: dict[str, Any] = {}
        self._metadata: dict[str, dict] = {}
        self._history: list[dict] = []
        self._trace: list[dict] = []
        # One counter orders history writes and trace entries together, so a
        # trace entry can be matched to the writes that came before it.
        self._seq = 0
        self._on_trace = on_trace
        self._on_set = on_set
        self._logger = logger

    def set(self, key: str, value: Any, source: str = "unknown") -> None:
        """Set a value in the blackboard.

        Args:
            key: Key to set
            value: Value to store
            source: Source of the write operation (e.g., tool name, "user_input")
        """
        self._data[key] = value
        self._metadata[key] = {
            "timestamp": datetime.now(),
            "source": source
        }
        self._seq += 1
        self._history.append({
            "action": "set",
            "key": key,
            "value": value,
            "source": source,
            "timestamp": datetime.now(),
            "seq": self._seq,
        })

        if self._logger:
            # Truncate large values for logging
            value_str = str(value)
            value_preview = value_str if len(value_str) <= 200 else value_str[:200] + f"... [{len(value_str)-200} more chars]"

            self._logger.debug(
                event_type="blackboard_write",
                message=f"Blackboard write: {key} = {value_preview}",
                data={
                    "key": key,
                    "value": value,
                    "source": source,
                    "value_type": type(value).__name__
                }
            )

        if self._on_set:
            self._on_set(key, value, source)

    def get(self, key: str) -> Any:
        # Exact keys retain precedence over paths for backwards compatibility.
        return resolve_path(self._data, key)

    def has(self, key: str) -> bool:
        try:
            self.get(key)
            return True
        except KeyError:
            return False

    def keys(self) -> list:
        return list(self._data.keys())

    def to_dict(self) -> dict:
        return self._data.copy()

    def log_trace(self, node_name: str, node_type: str, status: str, duration: float,
                  details: dict | None = None) -> None:
        """Log a node execution trace entry.

        Args:
            node_name: Name of the node
            node_type: Type of the node (e.g., ActionNode, SequenceNode)
            status: Execution status (success/failure/running)
            duration: Execution duration in seconds
            details: Optional node-specific diagnostics (tool and error for an
                ACTION, the condition and what it saw for a CONDITION)
        """
        entry = {
            "node": node_name,
            "type": node_type,
            "status": status,
            "duration": duration,
            "blackboard_keys": list(self._data.keys()),
            "timestamp": datetime.now(),
        }
        self._seq += 1
        entry["seq"] = self._seq
        if details:
            entry["details"] = details
        self._trace.append(entry)

        if self._logger:
            self._logger.debug(
                event_type="node_execution_trace",
                message=f"Node executed: {node_name} -> {status}",
                data={
                    "node_name": node_name,
                    "node_type": node_type,
                    "status": status,
                    "duration": duration,
                    "blackboard_keys": list(self._data.keys())
                }
            )

        if self._on_trace:
            self._on_trace(entry)

    def get_trace(self) -> list[dict]:
        return list(self._trace)

    def get_history(self) -> list[dict]:
        return list(self._history)

    def __repr__(self):
        return f"Blackboard(keys={list(self._data.keys())})"

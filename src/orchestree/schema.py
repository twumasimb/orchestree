"""Tool output schemas: rendering them for the planner and checking paths against them.

A schema (``Tool.returns``) is a JSON-like skeleton whose leaves are type
strings, e.g.::

    {"status": "ok | not_found",
     "candidates": [{"timestamp": "float seconds", "score": "float"}],
     "verdict?": "str"}

or a single type string for a plain-value tool (``"str (file path)"``). A key
ending in ``?`` is optional: present in some modes only. A list level accepts
any index (``a.0``, ``a[-1]``) and ``length``. ``None`` means unknown, and every
check that needs the schema is skipped.
"""
from typing import Any

from .blackboard import split_path


def _field(key: str) -> str:
    return key.removesuffix("?")


def format_returns(schema: Any) -> str:
    """Compact planner-facing rendering: field names and nesting, no type strings.

    {"status": .., "candidates": [{"timestamp": .., "score": ..}]}
        -> {status, candidates: [{timestamp, score}]}
    A plain type string renders as itself; a list of scalars as [<type>].
    """
    if isinstance(schema, dict):
        parts = []
        for key, value in schema.items():
            if isinstance(value, (dict, list)):
                parts.append(f"{key}: {format_returns(value)}")
            else:
                parts.append(str(key))
        return "{" + ", ".join(parts) + "}"
    if isinstance(schema, list):
        if not schema:
            return "[]"
        item = schema[0]
        if isinstance(item, (dict, list)):
            return "[" + format_returns(item) + "]"
        return "[" + str(item).split()[0] + "]"
    return str(schema)


def check_path(schema: Any, steps: list) -> str | None:
    """Walk `steps` (after the root key) through `schema`.

    Returns None when the path fits, or a message naming the first step that
    does not and the fields available at that level.
    """
    current = schema
    walked: list[str] = []
    for step in steps:
        if isinstance(current, dict):
            if step == "length" and not any(_field(k) == "length" for k in current):
                return None
            match = next((k for k in current if _field(k) == str(step)), None)
            if match is None:
                fields = ", ".join(_field(k) for k in current)
                where = ".".join(walked) or "the result"
                return f"no field '{step}' in {where}; available: {fields}"
            current = current[match]
        elif isinstance(current, list):
            if step == "length":
                return None
            if isinstance(step, int) or (isinstance(step, str) and step.lstrip("-").isdigit()):
                current = current[0] if current else None
            else:
                where = ".".join(walked) or "the result"
                return f"'{step}' indexes {where}, which is a list; use a number, [-1] or length"
        elif current is None:
            return None
        else:
            # A scalar leaf allows .length unless it is numeric or boolean.
            if step == "length" and not any(w in str(current) for w in ("float", "int", "bool")):
                return None
            where = ".".join(walked) or "the result"
            return f"{where} is a {current}, which has no field '{step}'"
        walked.append(str(step))
    return None


def reference_fits(schema: Any, path: str) -> tuple[bool, str | None]:
    """(fits, message) for a full reference 'root.a.b' against the root tool's schema."""
    if schema is None:
        return True, None
    try:
        steps = split_path(path)
    except ValueError as exc:
        return False, str(exc)
    message = check_path(schema, steps[1:])
    return message is None, message


def conforms(value: Any, schema: Any, where: str = "result") -> list[str]:
    """Problems with a real tool output against its schema (empty list: it conforms).

    Checks structure only: every non-optional field present, no undeclared
    field, lists element-wise. Leaf type strings are not enforced, except that
    a dict or list where the schema has a leaf (or vice versa) is reported.
    """
    problems: list[str] = []
    if schema is None:
        return problems
    if isinstance(schema, dict):
        if not isinstance(value, dict):
            return [f"{where}: expected an object, got {type(value).__name__}"]
        declared = {_field(k): k for k in schema}
        for key in value:
            if key not in declared:
                problems.append(f"{where}: field '{key}' is not declared")
        for name, key in declared.items():
            if name in value:
                problems.extend(conforms(value[name], schema[key], f"{where}.{name}"))
            elif not key.endswith("?"):
                problems.append(f"{where}: declared field '{name}' is missing")
        return problems
    if isinstance(schema, list):
        if not isinstance(value, list):
            return [f"{where}: expected a list, got {type(value).__name__}"]
        if schema:
            for i, item in enumerate(value):
                problems.extend(conforms(item, schema[0], f"{where}[{i}]"))
        return problems
    if isinstance(value, dict) and "dict" not in str(schema) and "object" not in str(schema):
        problems.append(f"{where}: expected {schema}, got an object")
    return problems

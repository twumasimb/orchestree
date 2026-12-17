"""Static checks on a composed behavior tree, before anything executes.

Built-in (generic) checks:

  schema      node types, required fields, CONDITION operators
  tools       every ACTION names a registered tool
  params      every parameter name is in the tool's signature
  flow        every blackboard reference is written earlier on every path that
              reaches it. Along each path two key sets are carried: `strict`,
              keys certainly written, and `possible`, keys a SELECTOR/PARALLEL
              branch may or may not have written. A reference to a merely
              possible key is a warning (it needs a guard), not an error.
  returns     a dotted reference 'key.field.0.sub' fits the output schema
              (Tool.returns) of the tool that wrote 'key'. Skipped for tools
              whose schema is unknown.
  fields      every field on a node is one orchestree reads. A misspelling of
              one ('ensure', 'output') is an error, since the field would be
              ignored; any other unknown field is a warning.
  ensures     an ACTION's clauses name keys on the blackboard after it runs
              ('$out' is its own output), fit its tool's returns, and can
              both hold and fail.

Experiment-specific checks (budgets, producer contracts) are passed in as
extra validators: callables ``(bt, tools) -> list[str]`` of errors, or
``-> (errors, warnings)``.
"""
import difflib
import inspect
import numbers
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from ..blackboard import split_path
from ..nodes.action import LITERAL, OUT, is_literal
from ..nodes.condition_evaluator import OPERATORS_WITH_VALUE, get_evaluator
from ..schema import _field, format_returns, reference_fits
from ..tool import Tool
from .inputs import is_hidden, preview

IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*((\.[A-Za-z0-9_-]+)|(\[-?\d+\]))*$")
TEMPLATE_RE = re.compile(r"\{([^{}]+)\}")


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {"ok": self.ok, "errors": list(self.errors), "warnings": list(self.warnings)}

    def repair_message(self) -> str:
        lines = [("The behavior tree was rejected by the plan validator. Fix every error below and "
                  "return the corrected behavior tree in the same format."), "", "ERRORS:"]
        lines += [f"- {e}" for e in self.errors]
        if self.warnings:
            lines += ["", "WARNINGS (not rejections; fix any that point at a real mistake):"]
            lines += [f"- {w}" for w in self.warnings]
        return "\n".join(lines)


def _walk_params(prefix: str, value, out: list) -> None:
    """Flatten params into [(path, value)] so strings nested in lists/dicts are reached.

    A {"$literal": x} value is plain text by request and is not walked.
    """
    if is_literal(value):
        return
    if isinstance(value, dict):
        for k, v in value.items():
            _walk_params(f"{prefix}.{k}", v, out)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _walk_params(f"{prefix}[{i}]", v, out)
    else:
        out.append((prefix, value))


def _root(ref: str) -> str | None:
    try:
        steps = split_path(ref)
    except ValueError:
        return None
    return steps[0] if isinstance(steps[0], str) else None


def _is_path(ref: str) -> bool:
    return "." in ref or "[" in ref


# numbers.Integral and numbers.Real take numpy scalars too; bool is excluded
# from int and float in _accepts, since True is not a count.
_ACCEPTS = {"str": (str,), "int": (numbers.Integral,), "float": (numbers.Real,),
            "bool": (bool,), "list": (list, tuple), "dict": (dict,), "none": (type(None),),
            "nonetype": (type(None),)}


def _split_top(text: str, sep: str) -> list[str]:
    """Split on sep outside brackets: 'dict[str, int | None] | None' -> 2 parts."""
    parts, depth, current = [], 0, []
    for ch in text:
        depth += (ch in "[(") - (ch in "])")
        if ch == sep and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    parts.append("".join(current).strip())
    return parts


def _accepted_names(annotation) -> tuple | None:
    """The builtin type names a parameter annotation accepts ('dict', 'none'), or
    None if it names anything else (Any, a class, Literal[...]) and so cannot be
    checked here. Optional[X], Union[X, Y] and X | Y are unpacked."""
    if annotation is inspect.Parameter.empty:
        return None
    text = annotation if isinstance(annotation, str) else (
        annotation.__name__ if isinstance(annotation, type) else str(annotation))
    names: tuple = ()
    for part in _split_top(text, "|"):
        head, _, inner = part.removeprefix("typing.").partition("[")
        base = head.strip().lower()
        if base in ("optional", "union") and inner.endswith("]"):
            members = [inner[:-1]] if base == "optional" else _split_top(inner[:-1], ",")
            for member in members:
                sub = _accepted_names(member)
                if sub is None:
                    return None
                names += sub
            if base == "optional":
                names += ("none",)
        elif base in _ACCEPTS:
            names += (base,)
        else:
            return None
    return names or None


def _accepts(names: tuple, value) -> bool:
    for name in names:
        if isinstance(value, bool) and name in ("int", "float"):
            continue
        if isinstance(value, _ACCEPTS[name]):
            return True
    return False


def _wanted(names: tuple) -> str:
    return " or ".join(sorted({"None" if n in ("none", "nonetype") else n for n in names}))


_NULLABLE_RE = re.compile(r"\b(none|null|optional)\b|\?", re.IGNORECASE)


def _may_be_none(schema) -> bool:
    """Whether a declared output schema lets the tool return None ('str | None')."""
    return isinstance(schema, str) and bool(_NULLABLE_RE.search(schema))


# Fields orchestree reads on each node type. NOTE_FIELDS are notes a planner
# may add (stored trees carry "name" and "reasoning"); they are ignored quietly.
NODE_FIELDS = {
    "ACTION": {"type", "tool", "params", "output_key", "ensures"},
    "CONDITION": {"type", "cond"},
    "SEQUENCE": {"type", "children"},
    "SELECTOR": {"type", "children"},
    "PARALLEL": {"type", "children", "success_policy", "failure_policy"},
}
NOTE_FIELDS = {"name", "reasoning", "description", "comment", "note", "notes"}

_ENUM_PART_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_TYPE_WORDS = {"str", "string", "int", "integer", "float", "number", "bool", "boolean", "dict",
               "object", "list", "array", "none", "null", "any", "optional"}


def iter_nodes(bt) -> Iterable[dict]:
    if not isinstance(bt, dict):
        return
    yield bt
    for kid in bt.get("children") or []:
        yield from iter_nodes(kid)


def _leaf(schema, steps: list):
    """The schema at `steps` below the root, or None if unknown or it does not fit."""
    current = schema
    for step in steps:
        if isinstance(current, dict):
            match = next((k for k in current if _field(k) == str(step)), None)
            if match is None:
                return None
            current = current[match]
        elif isinstance(current, list):
            current = current[0] if current else None
        else:
            return None
    return current


def _enum(leaf) -> set | None:
    """The values an enumerated leaf allows ('ok | not_found'), or None if it is a type."""
    if not isinstance(leaf, str) or "|" not in leaf:
        return None
    parts = [p.strip() for p in leaf.split("|")]
    if all(_ENUM_PART_RE.match(p) and p.lower() not in _TYPE_WORDS for p in parts):
        return set(parts)
    return None


def iter_actions(bt) -> Iterable[dict]:
    if not isinstance(bt, dict):
        return
    if str(bt.get("type", "")).upper() == "ACTION":
        yield bt
    for kid in bt.get("children") or []:
        yield from iter_actions(kid)


class PlanValidator:
    """Validate a BT JSON against a tool registry before it runs."""

    def __init__(self, tools: dict[str, Tool], initial_keys: Sequence[str] = (),
                 extra: list[Callable] | None = None):
        self.tools = tools
        self.initial_keys = tuple(initial_keys)
        self.extra = list(extra or [])

    # ------------------------------------------------------------------ public

    def validate(self, bt, initial_keys: Sequence[str] | None = None,
                 structure: bool = True, flow: bool = True,
                 inputs: dict | None = None) -> ValidationReport:
        """structure: schema, tool names, parameter names. flow: data flow and
        references against `returns`, then the extra validators. Flow assumes a
        structurally valid tree: with structure=True it is skipped when the
        structure checks fail, since unresolved signatures would only add noise.

        inputs: the input values, when known. A parameter that names an input
        whose type its annotation rejects (a file path where an image dict is
        wanted) is then an error, so the planner repairs it.
        """
        report = ValidationReport()
        self._inputs = dict(inputs or {})
        keys = tuple(self.initial_keys if initial_keys is None else initial_keys)
        if inputs and initial_keys is None:
            keys = tuple(dict.fromkeys((*keys, *inputs)))
        if not isinstance(bt, dict):
            report.errors.append("the tree is not a JSON object")
            return report
        if structure:
            try:
                validate_bt_structure(bt)
            except Exception as exc:  # noqa: BLE001  shape errors are report lines
                report.errors.append(f"schema: {exc}")
                return report
            self._check_fields(bt, report)
            self._check_tools_and_params(bt, report)
            if report.errors or not flow:
                return report
        self._check_flow(bt, keys, report)
        for check in self.extra:
            result = check(bt, self.tools)
            if isinstance(result, tuple):
                errors, warnings = result
                report.errors.extend(errors)
                report.warnings.extend(warnings)
            else:
                report.errors.extend(result or [])
        return report

    # ------------------------------------------------------------------ checks

    def _check_fields(self, bt: dict, report: ValidationReport) -> None:
        """A field orchestree does not read is ignored when the tree runs.

        Close to a field it does read ('ensure', 'output', 'param'): an error,
        since the planner meant that field and it would silently vanish.
        Otherwise a warning.
        """
        for node in iter_nodes(bt):
            node_type = str(node.get("type", "")).upper()
            known = NODE_FIELDS.get(node_type)
            if known is None:
                continue
            label = (f"ACTION {node.get('tool')} -> {node.get('output_key')}"
                     if node_type == "ACTION" else node_type)
            for name in node:
                if name in known or name in NOTE_FIELDS:
                    continue
                close = difflib.get_close_matches(str(name), sorted(known - {"type"}), n=1,
                                                  cutoff=0.6)
                if close:
                    report.errors.append(f"{label}: unknown field '{name}'; did you mean "
                                         f"'{close[0]}'? An unknown field is ignored when the "
                                         "tree runs")
                else:
                    report.warnings.append(f"{label}: field '{name}' is not one orchestree reads "
                                           f"on a {node_type} ({', '.join(sorted(known))}); it "
                                           "is ignored")

    def _check_tools_and_params(self, bt: dict, report: ValidationReport) -> None:
        n_actions = 0
        for node in iter_actions(bt):
            n_actions += 1
            raw_name = node.get("tool")
            name = raw_name if isinstance(raw_name, str) else ""
            where = f"ACTION {name} -> {node.get('output_key')}"
            tool = self.tools.get(name)
            if tool is None:
                report.errors.append(f"{where}: unknown tool '{name}'; the only tools are "
                                     f"{', '.join(sorted(self.tools))}")
                continue
            params = node.get("params") or {}
            if not isinstance(params, dict):
                report.errors.append(f"{where}: params must be an object")
                continue
            sig = inspect.signature(tool.handler)
            if any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
                continue
            for pname in params:
                if pname not in sig.parameters:
                    report.errors.append(f"{where}: unknown parameter '{pname}'; signature is "
                                         f"{name}{sig}")
        if n_actions == 0:
            report.errors.append("the tree has no ACTION node")

    def _check_flow(self, bt: dict, initial_keys: tuple, report: ValidationReport) -> None:
        declared = {node.get("output_key") or f"{node.get('tool')}_result": node.get("tool")
                    for node in iter_actions(bt)}
        # Every tool that writes each key anywhere in the tree, for the guard check.
        writers: dict[str, list] = {}
        inputs = set(initial_keys)
        for node in iter_actions(bt):
            out = node.get("output_key") or f"{node.get('tool')}_result"
            writers.setdefault(out, []).append(node.get("tool"))
        producers: dict[str, str] = {}
        written: dict[str, int] = {}
        errors, warnings = report.errors, report.warnings

        def check_schema(where: str, ref: str) -> None:
            root = _root(ref)
            tool = self.tools.get(producers.get(root or "", ""))
            if tool is None or tool.returns is None or not _is_path(ref):
                return
            fits, message = reference_fits(tool.returns, ref)
            if not fits:
                errors.append(f"{where}: '{ref}': {tool.name} returns "
                              f"{format_returns(tool.returns)}; {message}")

        def classify(where: str, value: str, strict: set, possible: set) -> None:
            root = _root(value)
            if value in strict or (root in strict and _is_path(value)):
                check_schema(where, value)
                return
            if root in possible and (value == root or _is_path(value)):
                warnings.append(f"{where}: '{value}' is written inside a SELECTOR or PARALLEL "
                                "branch that may not run; guard it with a CONDITION before reading it")
                check_schema(where, value)
                return
            templates = TEMPLATE_RE.findall(value)
            if templates:
                for var in templates:
                    var = var.strip()
                    var_root = _root(var)
                    if var_root not in strict and var_root not in possible:
                        errors.append(f"{where}: template variable '{{{var}}}' is not on the "
                                      "blackboard at this point")
                    else:
                        check_schema(where, var)
                return
            if IDENT_RE.match(value) and root is not None:
                if value in declared or root in declared:
                    errors.append(f"{where}: '{value}' is produced later in the tree, or only on a "
                                  "path that does not reach this node")
                elif "_" in value or _is_path(value):
                    warnings.append(f"{where}: '{value}' reads like a blackboard key but nothing "
                                    "produces it; if it is meant as a literal string, ignore this")

        def check_input_types(where: str, tool: Tool, sig, params: dict) -> None:
            """A parameter that names an input of a type its annotation rejects.

            The planner sees key names, so it passed the input 'part_a' (a file
            path) straight to count_blobs(image: dict). Checked: a top-level
            param that names an input, and a required param left out of params
            that auto-fills from an input of its own name; in both, only an
            input that no step seen so far has overwritten. Nested params,
            templates and annotations it cannot read are not checked.
            """
            candidates = [(pname, value, "names") for pname, value in params.items()
                          if isinstance(value, str) and pname in sig.parameters]
            candidates += [(pname, pname, "auto-fills from")
                           for pname, p in sig.parameters.items()
                           if pname not in params and p.default is p.empty
                           and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
            for pname, key, how in candidates:
                if key not in self._inputs or key in producers:
                    continue
                names = _accepted_names(sig.parameters[pname].annotation)
                held = self._inputs[key]
                if names is None or _accepts(names, held):
                    continue
                wanted = _wanted(names)
                shown = "hidden" if is_hidden(key, held) else preview(held, 60)
                fix = (f"or, if you meant the text '{key}' itself, write "
                       f"{{\"{LITERAL}\": \"{key}\"}}" if how == "names"
                       else f"and pass it as '{pname}'")
                errors.append(
                    f"{where} param '{pname}' {how} the input '{key}', which holds a "
                    f"{type(held).__name__} ({shown}), but {tool.name} takes {wanted}; produce "
                    f"a {wanted} from it with another tool first, {fix}")

        def check_action(node: dict, strict: set, possible: set) -> str:
            raw_name = node.get("tool")
            name = raw_name if isinstance(raw_name, str) else ""
            params = node.get("params") or {}
            out_key = node.get("output_key") or f"{name}_result"
            where = f"ACTION {name} -> {out_key}"
            tool = self.tools[name]
            if not node.get("output_key"):
                warnings.append(f"{where}: no output_key, so the result lands under the default "
                                f"'{out_key}'; name it so later nodes can reference it")
            written[out_key] = written.get(out_key, 0) + 1
            if written[out_key] > 1:
                warnings.append(f"{where}: output_key '{out_key}' is written more than once; the "
                                "later write hides the earlier evidence")
            flat: list = []
            for pname, value in params.items():
                _walk_params(pname, value, flat)
            for path, value in flat:
                if isinstance(value, str):
                    classify(f"{where} param '{path}'", value, strict, possible)
            sig = inspect.signature(tool.handler)
            check_input_types(where, tool, sig, params)
            # ActionNode auto-fills a parameter whose name is a blackboard key,
            # so a missing required parameter is only an error if it cannot be.
            for pname, p in sig.parameters.items():
                if p.default is not p.empty or p.kind not in (p.POSITIONAL_OR_KEYWORD,
                                                              p.KEYWORD_ONLY):
                    continue
                if pname in params or pname in strict:
                    continue
                if pname in possible:
                    warnings.append(f"{where}: required parameter '{pname}' is left to auto-fill "
                                    "from a blackboard key that may not have been written")
                else:
                    errors.append(f"{where}: required parameter '{pname}' is missing and cannot "
                                  "be auto-filled from the blackboard")
            producers.setdefault(out_key, name)
            for clause in node.get("ensures") or []:
                check_ensures(where, tool, out_key, clause, strict | {out_key}, possible)
            return out_key

        def check_ensures(where: str, tool: Tool, out_key: str, clause: dict,
                          strict: set, possible: set) -> None:
            raw = str(clause.get("key", ""))
            op = str(clause.get("op", "")).lower()
            value = clause.get("value")
            label = f"{where} ensures {op} {raw}" + (f" {value!r}" if "value" in clause else "")
            own = raw == OUT or raw.startswith((OUT + ".", OUT + "["))
            key = out_key + raw[len(OUT):] if own else raw
            root = _root(key)
            if root not in strict and root not in possible:
                errors.append(f"{label}: '{raw}' is not on the blackboard after this node; use "
                              f"'{OUT}' or '{OUT}.<field>' for this node's own result")
                return
            if root not in strict:
                warnings.append(f"{label}: '{raw}' may not have been written on this path")
            if root == out_key:
                schema = tool.returns
            else:
                schema = getattr(self.tools.get(producers.get(root or "", "")), "returns", None)
            if schema is None:
                return
            if _is_path(key):
                fits, message = reference_fits(schema, key)
                if not fits:
                    errors.append(f"{label}: {tool.name if root == out_key else root} returns "
                                  f"{format_returns(schema)}; {message}")
                    return
            # A clause that cannot fail checks nothing; one that cannot hold
            # fails the node every time.
            never = None
            if root == out_key and not _is_path(key) and op in ("exists", "not_exists") \
                    and not _may_be_none(schema):
                never = "hold" if op == "not_exists" else "fail"
            if isinstance(schema, dict) and not _is_path(key) and root in strict \
                    and op in ("exists", "not_exists"):
                never = "hold" if op == "not_exists" else "fail"
            allowed = _enum(_leaf(schema, split_path(key)[1:])) if _is_path(key) else None
            if allowed is not None and op in ("equals", "not_equals") and isinstance(value, str) \
                    and value not in allowed:
                never = "hold" if op == "equals" else "fail"
            if never == "fail":
                errors.append(f"{label}: this clause can never fail, so it checks nothing; test a "
                              "field that can differ, e.g. a status")
            elif never == "hold":
                extra = f" (allowed: {', '.join(sorted(allowed))})" if allowed else ""
                errors.append(f"{label}: this clause can never hold{extra}, so the node would "
                              "always fail")

        def check_condition(node: dict, strict: set, possible: set) -> None:
            cond = node.get("cond") or {}
            key = str(cond.get("key", ""))
            where = f"CONDITION {cond.get('op')} {key}"
            root = _root(key)
            if root not in strict and root not in possible:
                errors.append(f"{where}: '{key}' is never on the blackboard before this node")
                return
            if root not in strict:
                warnings.append(f"{where}: '{key}' may not have been written on this path")
            check_schema(where, key)
            # exists fails on a missing key and on None. The guard decides
            # nothing only when the key is set on every path to it, it is not
            # an input (an input may be None), and every tool that writes it
            # anywhere declares a value that is never None.
            if (cond.get("op") not in ("exists", "not_exists") or _is_path(key)
                    or not isinstance(root, str) or root not in strict or root in inputs):
                return
            tools: list[Tool] = []
            for name in writers.get(root, []):
                tool = self.tools.get(name)
                if tool is None or tool.returns is None or _may_be_none(tool.returns):
                    return
                tools.append(tool)
            if not tools:
                return
            outcome = "passes" if cond.get("op") == "exists" else "fails"
            if all(isinstance(t.returns, dict) for t in tools):
                warnings.append(f"{where}: '{root}' is a result object that always exists after "
                                f"its ACTION succeeds, so this guard always {outcome}; test a "
                                f"field instead, e.g. '{root}.status' equals 'ok'")
            else:
                returns = ", ".join(f"{t.name} returns {format_returns(t.returns)}" for t in tools)
                warnings.append(f"{where}: '{root}' is written earlier on every path to this "
                                f"node and {returns}, never None, so this guard always "
                                f"{outcome}; remove it")

        def walk(node: dict, strict: set, possible: set):
            node_type = str(node.get("type", "")).upper()
            if node_type == "ACTION":
                key = check_action(node, strict, possible)
                return strict | {key}, possible | {key}
            if node_type == "CONDITION":
                check_condition(node, strict, possible)
                return strict, possible
            kids = node.get("children") or []
            if node_type == "SEQUENCE":
                for kid in kids:
                    strict, possible = walk(kid, strict, possible)
                return strict, possible
            if node_type == "SELECTOR":
                # Only keys every branch writes are certain afterwards.
                per_branch, poss = [], set(possible)
                for kid in kids:
                    s, p = walk(kid, set(strict), set(poss))
                    per_branch.append(s - strict)
                    poss |= p
                common = set.intersection(*per_branch) if per_branch else set()
                return strict | common, poss
            if node_type == "PARALLEL":
                new_strict, poss = set(), set(possible)
                for kid in kids:
                    s, p = walk(kid, set(strict), set(possible))
                    new_strict |= s - strict
                    poss |= p
                all_succeed = str(node.get("success_policy", "ALL")).upper() == "ALL"
                return (strict | new_strict if all_succeed else strict), poss | new_strict
            return strict, possible

        walk(bt, set(initial_keys), set(initial_keys))


def validate_bt_structure(bt_json: dict) -> bool:
    """
    Validate behavior tree JSON structure.

    Args:
        bt_json: Behavior tree node structure to validate

    Returns:
        True if valid

    Raises:
        ValueError: If structure is invalid with detailed error message
    """
    if not isinstance(bt_json, dict):
        raise ValueError("BT structure must be a dictionary")  # noqa: TRY004

    if "type" not in bt_json:
        raise ValueError("BT node missing 'type' field")

    node_type = bt_json["type"].upper()

    if node_type in ["SEQUENCE", "SELECTOR", "PARALLEL"]:
        if "children" not in bt_json:
            raise ValueError(f"{node_type} node must have 'children' field")

        if not isinstance(bt_json["children"], list):
            raise ValueError(f"{node_type} 'children' must be a list")

        if len(bt_json["children"]) == 0:
            raise ValueError(f"{node_type} must have at least one child")

        # Validate PARALLEL-specific policies
        if node_type == "PARALLEL":
            _validate_parallel_policies(bt_json)

        # Recursively validate children
        for child in bt_json["children"]:
            validate_bt_structure(child)

    elif node_type == "ACTION":
        if "tool" not in bt_json:
            raise ValueError("ACTION node must have 'tool' field")

        if not isinstance(bt_json["tool"], str):
            raise ValueError("ACTION 'tool' must be a string")

        if "ensures" in bt_json:
            _validate_ensures(bt_json)

    elif node_type == "CONDITION":
        _validate_condition_node(bt_json)

    else:
        raise ValueError(f"Unknown node type: {node_type}")

    return True


def _validate_parallel_policies(bt_json: dict) -> None:
    """
    Validate PARALLEL node policies.

    Args:
        bt_json: PARALLEL node JSON

    Raises:
        ValueError: If policies are invalid
    """
    # Validate success_policy if present
    if "success_policy" in bt_json:
        policy = bt_json["success_policy"]
        if not isinstance(policy, str):
            raise ValueError(f"PARALLEL 'success_policy' must be a string, got {type(policy)}")

        policy_upper = policy.upper()
        if policy_upper not in ("ALL", "ANY"):
            raise ValueError(
                f"PARALLEL 'success_policy' must be 'ALL' or 'ANY', got '{policy}'"
            )

    # Validate failure_policy if present
    if "failure_policy" in bt_json:
        policy = bt_json["failure_policy"]
        if not isinstance(policy, str):
            raise ValueError(f"PARALLEL 'failure_policy' must be a string, got {type(policy)}")

        policy_upper = policy.upper()
        if policy_upper not in ("ALL", "ANY"):
            raise ValueError(
                f"PARALLEL 'failure_policy' must be 'ALL' or 'ANY', got '{policy}'"
            )


def _validate_condition_node(bt_json: dict) -> None:
    """
    Validate CONDITION node structure.

    Args:
        bt_json: CONDITION node JSON

    Raises:
        ValueError: If condition structure is invalid
    """
    if "cond" not in bt_json:
        raise ValueError("CONDITION node must have 'cond' field")

    condition = bt_json["cond"]

    if not isinstance(condition, dict):
        raise ValueError(  # noqa: TRY004
            f"CONDITION 'cond' must be a dictionary, got {type(condition)}"
        )

    # Validate required fields
    if "op" not in condition:
        raise ValueError("CONDITION 'cond' must have 'op' (operator) field")

    if "key" not in condition:
        raise ValueError("CONDITION 'cond' must have 'key' (blackboard key) field")

    # Validate operator type
    if not isinstance(condition["op"], str):
        raise ValueError(  # noqa: TRY004
            f"CONDITION 'op' must be a string, got {type(condition['op'])}"
        )

    # Validate key type
    if not isinstance(condition["key"], str):
        raise ValueError(  # noqa: TRY004
            f"CONDITION 'key' must be a string, got {type(condition['key'])}"
        )

    _check_operator(condition, "CONDITION")


def _validate_ensures(bt_json: dict) -> None:
    """An ACTION's ensures: a list of conditions in the CONDITION language."""
    ensures = bt_json["ensures"]
    tool = bt_json.get("tool")
    if not isinstance(ensures, list):
        raise ValueError(  # noqa: TRY004
            f"ACTION {tool} 'ensures' must be a list of conditions, got {type(ensures).__name__}")
    for clause in ensures:
        where = f"ACTION {tool} ensures"
        if not isinstance(clause, dict):
            raise ValueError(  # noqa: TRY004
                f"{where}: each clause must be an object like "
                f'{{"op": "equals", "key": "$out.status", "value": "ok"}}, got {clause!r}')
        if "op" not in clause or "key" not in clause:
            raise ValueError(f"{where}: each clause must have 'op' and 'key', got {clause!r}")
        if not isinstance(clause["op"], str) or not isinstance(clause["key"], str):
            raise ValueError(  # noqa: TRY004  structure errors are ValueError
                f"{where}: 'op' and 'key' must be strings, got {clause!r}")
        _check_operator(clause, where)


def _check_operator(condition: dict, where: str) -> None:
    """The operator is registered and has the value it compares against.

    Operators registered on the default evaluator count, so a custom operator
    a caller registered passes too.
    """
    valid_operators = set(get_evaluator().operators)
    op = condition["op"].lower()
    if op not in valid_operators:
        raise ValueError(
            f"{where} 'op' must be one of {sorted(valid_operators)}, got '{op}'"
        )
    if op in OPERATORS_WITH_VALUE and "value" not in condition:
        raise ValueError(f"{where} with operator '{op}' must have 'value' field")
    if op == "matches":
        try:
            re.compile(condition["value"])
        except (TypeError, re.error) as exc:
            raise ValueError(f"{where} 'matches' value is not a regular expression: {exc}") from None
    if op == "between":
        bounds = condition["value"]
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or not all(isinstance(b, (int, float)) and not isinstance(b, bool) for b in bounds)
                or bounds[0] > bounds[1]):
            raise ValueError(f"{where} 'between' value must be [low, high] numbers with "
                             f"low <= high, got {bounds!r}")

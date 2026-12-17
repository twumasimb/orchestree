"""Recovery when a behavior tree fails: grow it at the failed node, retry, or replan.

The tree runs once as usual. Only if the whole tree fails (so the planner's
own fallbacks have been tried) does recovery act, then tick the tree again.
Up to `max_recoveries` times per run:

  grow    The failure that stopped the tree (the last failed ACTION or
          CONDITION, in tick order) is wrapped as SELECTOR[node, SEQUENCE[
          subtree, goal checks]]. The planner writes the subtree, which must
          write the failed node's key; the library appends the node's goal as
          CONDITION checks, so the subtree meets the same contract whether or
          not the planner wrote it. Nodes that already ran keep their result.
  retry   The failed ACTION runs again (a fresh call); everything else keeps
          its result.
  replan  The planner writes a new tree from the top, seeing the blackboard
          and what failed; the blackboard keeps what the first tree found.

A node's goal comes from why it failed:
  contract  an ACTION failed a declared status, a tool check or an ensures:
            its key, with every ensures clause and status that is checkable
  condition a CONDITION did not hold: the condition itself (backchaining)
  error     an ACTION raised: its key is written

Every attempt is recorded (ExecutionResult.recoveries).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from ..blackboard import Blackboard
from ..node import Node
from ..nodes.action import ActionNode, is_literal
from ..nodes.condition import ConditionNode
from ..nodes.control import ParallelNode, SelectorNode, SequenceNode
from ..planning.composer import BTComposer
from ..planning.prompts import build_growth_prompt
from ..planning.validator import TEMPLATE_RE, PlanValidator, _root
from ..schema import format_returns, reference_fits
from ..status import NodeStatus
from ..verification import CONTRACT_ERRORS

if TYPE_CHECKING:
    from ..runlog import OrchestratorLogger
    from .engine import ExecutionEngine
    from .parser import BTParser

STRATEGIES = ("grow", "retry", "replan")
CHECK_NAME = "contract check"


# ------------------------------------------------------------------ tree JSON

def tree_to_json(node: Node) -> dict:
    """The tree as it stands now, in tree JSON (grown subtrees included)."""
    if isinstance(node, ActionNode):
        out: dict[str, Any] = {"type": "ACTION", "tool": node.tool.name, "params": node.params}
        if node.output_key:
            out["output_key"] = node.output_key
        if node.ensures:
            out["ensures"] = node.ensures
        return out
    if isinstance(node, ConditionNode):
        out = {"type": "CONDITION", "cond": node.condition}
        if node.name == CHECK_NAME:
            out["name"] = CHECK_NAME
        return out
    kids = [tree_to_json(c) for c in node.get_children()]
    if isinstance(node, ParallelNode):
        return {"type": "PARALLEL", "success_policy": node.success_policy,
                "failure_policy": node.failure_policy, "children": kids}
    kind = "SELECTOR" if isinstance(node, SelectorNode) else "SEQUENCE"
    return {"type": kind, "children": kids}


def iter_tree(node: Node):
    yield node
    for child in node.get_children():
        yield from iter_tree(child)


def remember_all(root: Node) -> None:
    for node in iter_tree(root):
        if isinstance(node, ActionNode):
            node.remember = True


def _replace(root: Node, old: Node, new: Node) -> Node:
    """root with `old` replaced by `new` in its parent's children (or as root)."""
    if root is old:
        return new
    for node in iter_tree(root):
        children = node.get_children()
        for i, child in enumerate(children):
            if child is old:
                children[i] = new
                return root
    raise ValueError(f"node {old!r} is not in the tree")


# ------------------------------------------------------------------- targets

def _trigger(node: Node) -> str | None:
    if isinstance(node, ConditionNode):
        return "condition"
    if isinstance(node, ActionNode):
        details = node._details or {}
        return "contract" if details.get("error_type") in CONTRACT_ERRORS else "error"
    return None


def find_target(root: Node, since: int, exclude: set, actions_only: bool = False) -> Node | None:
    """The leaf that failed last in this pass (trace sequence > since), not in exclude."""
    best = None
    for node in iter_tree(root):
        if not isinstance(node, (ActionNode, ConditionNode)) or id(node) in exclude:
            continue
        if actions_only and not isinstance(node, ActionNode):
            continue
        if node.name == CHECK_NAME:
            continue
        if node.last_status is NodeStatus.FAILURE and (node.last_seq or 0) > since \
                and (best is None or (node.last_seq or 0) > (best.last_seq or 0)):
            best = node
    return best


def describe_failure(node: Node, blackboard: Blackboard) -> tuple[str, str, list[dict], list[str]]:
    """(key, failure text, goal clauses, reasons) for a failed leaf."""
    if isinstance(node, ConditionNode):
        cond = dict(node.condition)
        key = str(_root(str(cond.get("key"))) or cond.get("key"))
        seen = blackboard.get(cond["key"]) if blackboard.has(cond["key"]) else "(does not resolve)"
        reason = f"the condition {_clause_text(cond)} did not hold; {cond['key']} is {_short(seen)}"
        return key, f"CONDITION {json.dumps(cond)}\nWhy: {reason}", [cond], [reason]
    assert isinstance(node, ActionNode)
    key = node.result_key
    details = node._details or {}
    reasons = [r for r in str(details.get("error", "it failed")).split("; ") if r]
    goal = [{**c, "key": node.resolve_out(str(c.get("key", "")))} for c in node.ensures]
    statuses = sorted(getattr(node.tool, "failure_statuses", ()) or ())
    for status in statuses:
        goal.append({"op": "not_equals", "key": f"{key}.{node.tool.status_key}", "value": status})
    if not goal:
        goal = [{"op": "exists", "key": key}]
    spec = {"type": "ACTION", "tool": node.tool.name, "params": node.params, "output_key": key}
    if node.ensures:
        spec["ensures"] = node.ensures
    text = (f"ACTION {json.dumps(spec)}\nWhy: " + "; ".join(reasons)
            + (f"\nIt wrote: {key} = {_short(blackboard.get(key), 400)}" if blackboard.has(key)
               and details.get("error_type") in CONTRACT_ERRORS else ""))
    return key, text, goal, reasons


def _clause_text(c: dict) -> str:
    return " ".join(str(p) for p in (c.get("op"), c.get("key"), c.get("value")) if p is not None)


def _short(value: Any, limit: int = 200) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def later_reads(tree: dict, key: str) -> list[str]:
    """Paths into `key` that nodes of the tree read (params, templates, conditions)."""
    found: list[str] = []

    def note(ref: str):
        ref = ref.strip()
        if _root(ref) == key and ref != key and ref not in found:
            found.append(ref)

    def walk(node):
        if not isinstance(node, dict):
            return
        if str(node.get("type", "")).upper() == "ACTION":
            for value in _walk_values(node.get("params") or {}):
                if isinstance(value, str):
                    note(value)
                    for var in TEMPLATE_RE.findall(value):
                        note(var)
        if str(node.get("type", "")).upper() == "CONDITION" and node.get("name") != CHECK_NAME:
            note(str((node.get("cond") or {}).get("key", "")))
        for kid in node.get("children") or []:
            walk(kid)
    walk(tree)
    return found


def _walk_values(value):
    """Every leaf value in params, skipping {"$literal": ...} text."""
    if is_literal(value):
        return
    if isinstance(value, dict):
        for v in value.values():
            yield from _walk_values(v)
    elif isinstance(value, list):
        for v in value:
            yield from _walk_values(v)
    else:
        yield value


def certainly_writes(bt: dict, key: str) -> bool:
    """Whether every way the subtree can succeed writes `key`."""
    kind = str(bt.get("type", "")).upper()
    kids = bt.get("children") or []
    if kind == "ACTION":
        return bt.get("output_key") == key
    if kind == "SEQUENCE":
        return any(certainly_writes(k, key) for k in kids)
    if kind == "SELECTOR":
        return bool(kids) and all(certainly_writes(k, key) for k in kids)
    if kind == "PARALLEL":
        if str(bt.get("success_policy", "ALL")).upper() == "ALL":
            return any(certainly_writes(k, key) for k in kids)
        return bool(kids) and all(certainly_writes(k, key) for k in kids)
    return False


def subtree_validator(tools: dict, key: str, reads: list[str], existing: set,
                      failed: dict | None) -> PlanValidator:
    """The plan validator plus the growth rules."""

    def rules(bt, tools_):
        errors = []
        if not certainly_writes(bt, key):
            errors.append(f'the subtree must write "{key}" on every path that succeeds; the last '
                          f'action on each path needs "output_key": "{key}"')
        for node in _iter_json(bt):
            if str(node.get("type", "")).upper() != "ACTION":
                continue
            out = node.get("output_key")
            if out and out != key and out in existing:
                errors.append(f'output_key "{out}" is already on the blackboard; give it a new name')
            if failed and node.get("tool") == failed.get("tool") \
                    and (node.get("params") or {}) == (failed.get("params") or {}):
                errors.append(f"ACTION {node.get('tool')} repeats the failed call with the same "
                              "params; change what it is asked or use another way")
            tool = tools_.get(node.get("tool"))
            if out == key and tool is not None and tool.returns is not None:
                for ref in reads:
                    fits, message = reference_fits(tool.returns, ref)
                    if not fits:
                        errors.append(f"later steps read '{ref}', but {tool.name} returns "
                                      f"{format_returns(tool.returns)}; {message}")
        return errors

    return PlanValidator(tools, extra=[rules])


def _iter_json(bt):
    if isinstance(bt, dict):
        yield bt
        for kid in bt.get("children") or []:
            yield from _iter_json(kid)


# ------------------------------------------------------------------- the loop

class Recovery:
    """Runs a parsed tree and recovers when it fails. See the module docstring."""

    def __init__(self, strategy: str, composer: BTComposer, parser: BTParser, tools: dict,
                 max_recoveries: int = 2, max_retries: int = 3, node_contracts: bool = False):
        if strategy not in STRATEGIES:
            raise ValueError(f"recovery must be one of {STRATEGIES} or None, got {strategy!r}")
        self.strategy = strategy
        self.composer = composer
        self.parser = parser
        self.tools = tools
        self.max_recoveries = max_recoveries
        self.max_retries = max_retries
        self.node_contracts = node_contracts

    def run(self, root: Node, task: str, blackboard: Blackboard, engine: ExecutionEngine,
            logger: OrchestratorLogger | None = None) -> tuple[NodeStatus, Node, list[dict]]:
        """Returns (final status, final root, one record per recovery)."""
        remember_all(root)
        since = blackboard._seq
        status, _ = engine.execute(root, blackboard, logger=logger)
        records: list[dict] = []
        tried: set = set()
        while status is NodeStatus.FAILURE and len(records) < self.max_recoveries:
            target = find_target(root, since, tried, actions_only=self.strategy == "retry")
            if target is None:
                break
            record = {"strategy": self.strategy, "node": target.name,
                      "node_type": "ACTION" if isinstance(target, ActionNode) else "CONDITION",
                      "trigger": _trigger(target)}
            key, failure, goal, reasons = describe_failure(target, blackboard)
            record.update(key=key, reasons=reasons, goal=[_clause_text(g) for g in goal])
            try:
                if self.strategy == "grow":
                    tried.add(id(target))
                    root = self._grow(root, target, key, failure, goal, task, blackboard, logger,
                                      record)
                elif self.strategy == "retry":
                    assert isinstance(target, ActionNode)
                    target.forget()
                else:
                    tried.add(id(target))
                    root = self._replan(failure, task, blackboard, logger, record)
            except Exception as exc:  # noqa: BLE001  a failed recovery is recorded, not raised
                record.update(outcome="planner_failed", error=f"{type(exc).__name__}: {exc}",
                              attempts=list(self.composer.last_attempts))
                records.append(record)
                if logger:
                    logger.warning(event_type="recovery_failed", message=record["error"],
                                   data=record)
                continue
            since = blackboard._seq
            status, _ = engine.execute(root, blackboard, logger=logger)
            record["status_after"] = status.value
            record["outcome"] = "recovered" if status is NodeStatus.SUCCESS else "still_failed"
            records.append(record)
            if logger:
                logger.info(event_type="recovery", message=f"{self.strategy} at {target.name}: "
                            f"{record['outcome']}", data=record)
        return status, root, records

    # ------------------------------------------------------------- strategies

    def _context(self, blackboard: Blackboard) -> tuple[str, str]:
        tools_str = "\n".join(self.composer.format_tool(n, t) for n, t in self.tools.items())
        values = blackboard.to_dict()
        board = self.composer.format_inputs(list(values), values,
                                            max(self.composer.input_preview_chars, 400))
        return tools_str, board

    def _grow(self, root, target, key, failure, goal, task, blackboard, logger, record) -> Node:
        tree = tree_to_json(root)
        reads = later_reads(tree, key)
        failed_spec = ({"tool": target.tool.name, "params": target.params}
                       if isinstance(target, ActionNode) else None)
        avoid = (f"{target.tool.name} with params {json.dumps(target.params)}"
                 if failed_spec else "the same check without first writing its key")
        tools_str, board = self._context(blackboard)
        prompt = build_growth_prompt(task, json.dumps(tree, indent=1), failure,
                                     [_clause_text(g) for g in goal], key, reads, avoid, board,
                                     tools_str, contracts=self.node_contracts)
        existing = set(blackboard.keys())
        validator = subtree_validator(self.tools, key, reads, existing, failed_spec)
        subtree_json = self.composer.generate_from_prompt(
            prompt, input_keys=list(existing), max_retries=self.max_retries, logger=logger,
            inputs=blackboard.to_dict(), validator=validator, role="recovery")
        report = self.composer.last_report
        record.update(subtree=subtree_json, attempts=list(self.composer.last_attempts),
                      validation=report.to_dict() if report is not None else None)
        if report is not None and not report.ok:
            raise ValueError("the subtree failed validation: " + "; ".join(report.errors))
        subtree = self.parser.parse(subtree_json, logger=logger)
        checks = [ConditionNode(dict(g), name=CHECK_NAME) for g in goal]
        branch = SequenceNode([subtree, *checks])
        grown = SelectorNode([target, branch])
        remember_all(grown)
        return _replace(root, target, grown)

    def _replan(self, failure, task, blackboard, logger, record) -> Node:
        values = blackboard.to_dict()
        note = (f"{task}\n\nAn earlier behavior tree for this task failed. What failed:\n{failure}\n"
                "The blackboard keeps everything it found (listed below with the inputs); use "
                "those keys instead of recomputing them.")
        prompt = self.composer._build_prompt(note, self.tools, list(values), values)
        tree_json = self.composer.generate_from_prompt(
            prompt, input_keys=list(values), max_retries=self.max_retries, logger=logger,
            inputs=values, validator=self.composer.validator or PlanValidator(self.tools),
            role="recovery")
        report = self.composer.last_report
        record.update(tree=tree_json, attempts=list(self.composer.last_attempts),
                      validation=report.to_dict() if report is not None else None)
        if report is not None and not report.ok:
            raise ValueError("the new tree failed validation: " + "; ".join(report.errors))
        root = self.parser.parse(tree_json, logger=logger)
        remember_all(root)
        return root


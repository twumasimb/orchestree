from typing import TYPE_CHECKING, Optional

from ..node import Node
from ..nodes.action import ActionNode
from ..nodes.condition import ConditionNode
from ..nodes.control import ParallelNode, SelectorNode, SequenceNode
from ..planning.validator import validate_bt_structure
from ..tool import Tool

if TYPE_CHECKING:
    from orchestree.runlog import OrchestratorLogger


class BTParser:
    def __init__(self, tools: dict[str, Tool], strict_paths: bool = False):
        self.tools = tools
        self.strict_paths = strict_paths

    def parse(self, bt_json: dict, logger: Optional["OrchestratorLogger"] = None, _depth: int = 0) -> Node:
        node = self._parse(bt_json, logger=logger, _depth=_depth)
        node.spec = bt_json
        return node

    def _parse(self, bt_json: dict, logger: Optional["OrchestratorLogger"] = None, _depth: int = 0) -> Node:
        """Parse behavior tree JSON into Node objects.

        Args:
            bt_json: Behavior tree JSON dictionary
            logger: Optional logger for detailed logging
            _depth: Internal recursion depth tracker

        Returns:
            Root Node of the parsed tree
        """
        # Log parsing start (only at root level)
        if _depth == 0 and logger:
            logger.info(
                event_type="parsing_started",
                message="Starting behavior tree parsing"
            )

        # Validate structure
        try:
            validate_bt_structure(bt_json)
        except Exception as e:
            if logger:
                logger.error(
                    event_type="validation_failed",
                    message=f"BT structure validation failed: {e!s}",
                    data={"error": str(e), "bt_json": bt_json}
                )
            raise

        node_type = bt_json["type"].upper()

        if node_type == "SEQUENCE":
            children = [self.parse(child, logger=logger, _depth=_depth + 1) for child in bt_json["children"]]
            return SequenceNode(children)

        elif node_type == "SELECTOR":
            children = [self.parse(child, logger=logger, _depth=_depth + 1) for child in bt_json["children"]]
            return SelectorNode(children)

        elif node_type == "PARALLEL":
            children = [self.parse(child, logger=logger, _depth=_depth + 1) for child in bt_json["children"]]
            success_policy = bt_json.get("success_policy", "ALL").upper()
            failure_policy = bt_json.get("failure_policy", "ANY").upper()
            return ParallelNode(
                children,
                success_policy=success_policy,
                failure_policy=failure_policy
            )

        elif node_type == "ACTION":
            tool_name = bt_json["tool"]
            if tool_name not in self.tools:
                if logger:
                    logger.error(
                        event_type="unknown_tool",
                        message=f"Unknown tool: {tool_name}",
                        data={"tool_name": tool_name, "available_tools": list(self.tools.keys())}
                    )
                raise ValueError(f"Unknown tool: {tool_name}")

            tool = self.tools[tool_name]
            params = bt_json.get("params", {})
            output_key = bt_json.get("output_key", None)
            return ActionNode(tool, params, output_key=output_key, strict_paths=self.strict_paths,
                              ensures=bt_json.get("ensures") or None)

        elif node_type == "CONDITION":
            condition = bt_json.get("cond", None)
            if condition is None:
                if logger:
                    logger.error(
                        event_type="missing_condition",
                        message="CONDITION node missing 'cond' field",
                        data={"bt_json": bt_json}
                    )
                raise ValueError("CONDITION node must have 'cond' field")

            name = bt_json.get("name", None)
            return ConditionNode(condition, name=name)

        else:
            if logger:
                logger.error(
                    event_type="unknown_node_type",
                    message=f"Unknown node type: {node_type}",
                    data={"node_type": node_type, "bt_json": bt_json}
                )
            raise ValueError(f"Unknown node type: {node_type}")

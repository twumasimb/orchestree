from .node import Node
from .nodes.action import ActionNode
from .nodes.condition import ConditionNode
from .nodes.control import ParallelNode, SelectorNode, SequenceNode


def bt_to_mermaid(root: Node) -> str:
    """Traverse a behavior tree and return a Mermaid flowchart string."""
    lines = ["flowchart TD"]
    counter = [0]

    def get_id():
        nid = f"n{counter[0]}"
        counter[0] += 1
        return nid

    def traverse(node, parent_id=None):
        nid = get_id()
        lines.append(f"    {nid}{_node_shape(node)}")
        if parent_id is not None:
            lines.append(f"    {parent_id} --> {nid}")
        for child in node.get_children():
            traverse(child, nid)

    traverse(root)
    return "\n".join(lines)


def _node_shape(node: Node) -> str:
    if isinstance(node, SequenceNode):
        return '["SEQ"]'
    elif isinstance(node, SelectorNode):
        return '{"SEL"}'
    elif isinstance(node, ParallelNode):
        s = node.success_policy
        f = node.failure_policy
        return f'(("PAR\\ns:{s} f:{f}"))'
    elif isinstance(node, ActionNode):
        label = node.tool.name
        if node.output_key:
            label += f"\\n→ {node.output_key}"
        return f'("{label}")'
    elif isinstance(node, ConditionNode):
        cond = node.condition
        key = cond.get("key", "")
        op = cond.get("op", "")
        val = cond.get("value", "")
        text = f"{key} {op} {val}".strip() if val else f"{key} {op}"
        return f'{{{{"{text}"}}}}'
    else:
        return f'["{node.name}"]'


def display_bt(mermaid_str: str) -> None:
    """Render a Mermaid string inline in a Jupyter notebook."""
    try:
        from IPython.display import Markdown, display  # pyright: ignore[reportMissingImports]
        display(Markdown(f"```mermaid\n{mermaid_str}\n```"))
    except ImportError:
        print(mermaid_str)

"""Worked exemplars inserted into the planner prompt before the tool list."""
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Exemplar:
    task: str                        # question + options, as the planner sees the current one
    tree: dict                       # the BT JSON
    reasoning: str | None = None  # the derivation that produced the tree
    plan: str | None = None       # the strategy the tree carries out, shown as <plan>
    metadata: dict | None = None  # omitted in a metadata-free pool
    index: int | None = None      # position in its pool, when it came from one
    question: str | None = None
    choices: list[str] | None = None

    @staticmethod
    def task_text(question: str, choices: Sequence[str]) -> str:
        options = "\n".join(f"  {i}: {c}" for i, c in enumerate(choices))
        return f"Question: {question}\nChoices:\n{options}"

    @classmethod
    def from_pool(cls, pool: str | Path | dict) -> list["Exemplar"]:
        """Read an exemplar pool.json (fields question, choices, metadata, plan or reasoning, tree)."""
        loaded: object = pool if isinstance(pool, dict) else json.loads(Path(pool).read_text())
        if not isinstance(loaded, dict):
            raise TypeError("exemplar pool must be a JSON object")
        entries = loaded.get("exemplars")
        if not isinstance(entries, list):
            raise TypeError("exemplar pool has no exemplars list")
        exemplars: list[Exemplar] = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise TypeError("each exemplar must be an object")
            question = entry.get("question")
            choices = entry.get("choices")
            tree = entry.get("tree")
            if (
                not isinstance(question, str)
                or not isinstance(choices, list)
                or not isinstance(tree, dict)
            ):
                raise TypeError("an exemplar needs a question, choices, and a tree")
            choice_text = [str(choice) for choice in choices]
            reasoning = entry.get("reasoning")
            plan = entry.get("plan")
            metadata = entry.get("metadata")
            index = entry.get("index")
            exemplars.append(cls(
                task=cls.task_text(question, choice_text),
                tree=tree,
                reasoning=reasoning if isinstance(reasoning, str) else None,
                plan=plan if isinstance(plan, str) else None,
                metadata=metadata if isinstance(metadata, dict) else None,
                index=index if isinstance(index, int) else None,
                question=question,
                choices=choice_text,
            ))
        return exemplars


def render_exemplar(exemplar: Exemplar, number: int) -> str:
    """Default rendering of one exemplar inside the planner prompt."""
    parts = [f"EXEMPLAR {number}"]
    if exemplar.metadata:
        fields = ", ".join(f"{k}={v}" for k, v in exemplar.metadata.items())
        parts.append(f"Video metadata: {fields}")
    parts.append(exemplar.task)
    if exemplar.plan:
        parts.append(f"<plan>\n{exemplar.plan}\n</plan>")
    elif exemplar.reasoning:
        parts.append(f"Plan:\n{exemplar.reasoning}")
    parts.append("Tree:\n" + json.dumps(exemplar.tree, indent=2))
    return "\n".join(parts)


def load_exemplars(exemplars) -> list[Exemplar] | None:
    """Accept a list of Exemplar, a pool dict, or a path to pool.json."""
    if exemplars is None:
        return None
    if isinstance(exemplars, (str, Path, dict)):
        return Exemplar.from_pool(exemplars)
    return list(exemplars)


ExemplarSampler = Callable[[str, list[Exemplar]], list[Exemplar]]

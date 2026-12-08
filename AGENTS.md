# Notes for coding agents

Orchestree turns a natural-language task and a set of Python tools into a behavior tree, runs the tree, and summarizes the result. An LLM (through LiteLLM) writes the tree and the summary; everything else is plain Python.

## Commands

```bash
make install            # uv sync: .venv with test, lint and typing tools
make check              # lint + type + unit tests; must pass before you finish
make test               # unit tests only
make integration_tests  # live model calls; only when the change touches them
```

## Where things are

- `src/orchestree/orchestrator.py`: `Orchestrator.run`, the three phases (plan, execute, summarize)
- `src/orchestree/planning/`: the planner prompt (`prompts.py`), composer, plan validator, input previews
- `src/orchestree/runtime/`: JSON-to-node parser, execution engine, summarizer
- `src/orchestree/nodes/`: SEQUENCE, SELECTOR, PARALLEL, ACTION, CONDITION
- `src/orchestree/blackboard.py`: shared state, write history and path resolution (`a.b`, `a[0]`, `a.length`)
- `tests/unit_tests/`: offline tests; `tests/integration_tests/`: live tests

## Rules

- Unit tests never call a model. Monkeypatch `completion` (see `tests/unit_tests/test_agent.py`), or pass `plan=` a fixed tree.
- Every behavior change gets a unit test that fails without it.
- No module or subpackage may share a name with a standard-library module.
- Keep the public API in `src/orchestree/__init__.py` stable; if it changes, update README.md in the same change.
- Python 3.10 is the floor: no syntax newer than 3.10.

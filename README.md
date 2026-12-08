# Orchestree

[![CI](https://github.com/twumasimb/orchestree/actions/workflows/ci.yml/badge.svg)](https://github.com/twumasimb/orchestree/actions/workflows/ci.yml)
![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**LLM-powered workflow orchestration using behavior trees.**

Orchestree lets you define simple tools and automatically orchestrates them into complex workflows. Just describe what you want in natural language, and an LLM generates a behavior tree to accomplish it.

## What is Orchestree?

Orchestree bridges the gap between simple tool functions and complex multi-step workflows. Instead of manually chaining function calls or writing orchestration logic, you:

1. Define tools as simple Python functions
2. Describe your task in natural language
3. Let an LLM generate the workflow as a behavior tree
4. Execute the tree to get results

The LLM acts as a workflow designer, creating robust execution plans with proper sequencing, fallback strategies, conditional logic, and parallel execution.

## Key Features

- **Automatic Workflow Generation**: Natural language → Behavior tree via LLM
- **Tool Composition**: Simple functions become building blocks for complex tasks
- **Robust Execution**: Built-in support for fallbacks, guards, and error handling
- **Flexible Control Flow**: Sequential, parallel, conditional, and fallback patterns
- **State Management**: Blackboard pattern for inter-node communication
- **Chat Mode**: Persistent state across runs for multi-turn conversations
- **Full Explainability**: Verbose mode, structured logging, node-level tracing, and blackboard history
- **Model Agnostic**: Works with any LLM via [LiteLLM](https://docs.litellm.ai/docs/providers)

## Installation

```bash
pip install git+https://github.com/twumasimb/orchestree.git
```

To work on Orchestree itself, see [CONTRIBUTING.md](CONTRIBUTING.md) (`git clone`, then `make install`).

## Quick Start

Set the API key for your model's provider first, for example `export ANTHROPIC_API_KEY=...` for the Claude model below.

```python
from orchestree import Orchestrator, tool

@tool(description="Adds two numbers together")
def add(a: int, b: int) -> int:
    return a + b

@tool(description="Multiplies a number by 2")
def double(x: int) -> int:
    return x * 2

orchestrator = Orchestrator(
    model="claude-haiku-5-5",
    tools=[add, double]
)

result = orchestrator.run(
    task="Add 5 and 3, then double the result",
    inputs={"a": 5, "b": 3}
)

print(result.answer)  # 16
print(f"Duration: {result.duration:.2f}s")
```

### Using AI Agents

Create an LLM-backed tool with `Agent`. `description` is the planner's tool card and the system message:

```python
from orchestree import Orchestrator, Agent

analyst = Agent(
    name="analyst",
    description="Data analyst. Analyze the numbers you are given and report the pattern.",
)

writer = Agent(
    name="writer",
    description="Report writer. Turn the analysis into a short summary.",
)

orchestrator = Orchestrator(
    model="claude-haiku-5-5",
    tools=[analyst, writer]
)

result = orchestrator.run(
    task="Analyze the sales data and write a summary report",
    inputs={"sales_data": [100, 150, 200, 180]}
)
```

## How It Works

1. **Task Definition**: You provide a natural language task description and input data
2. **BT Generation**: The LLM generates a behavior tree (BT) in JSON format that orchestrates your tools
3. **BT Parsing**: The JSON is parsed into executable behavior tree nodes
4. **Execution**: The behavior tree executes, with nodes reading from and writing to a shared blackboard
5. **Result**: The summarizer reads the task and the leaf outputs and writes the answer. A `final_answer` key on the blackboard is one more leaf output. It is not returned on its own.

## Behavior Tree Nodes

Orchestrator generates behavior trees using five node types:

### Control Flow Nodes
- **SEQUENCE**: Execute children in order; succeeds only if all succeed
- **SELECTOR**: Try children in order until one succeeds (fallback/retry pattern)
- **PARALLEL**: Execute children concurrently with configurable success/failure policies

### Execution Nodes
- **ACTION**: Execute a tool function; parameters from blackboard or literals
- **CONDITION**: Guard/precondition check; evaluates blackboard state without calling tools

An ACTION parameter value is resolved in this order: a blackboard key gives
that key's value; a path (`rows[-1].customer`) gives the value it reaches, and
a path into a key that holds None fails the node; `{key}` inside a string is
replaced by the key's value; anything else is a literal. To pass a string that
happens to name a key as plain text, write `{"$literal": "region"}`. A
required parameter left out of `params` is filled from a blackboard key of the
same name; a parameter with a default keeps its default.

**CONDITION nodes** enable sophisticated workflows with state-based branching. They support operators like `exists`, `equals`, `gt`, `contains`, etc., allowing the LLM to add guards before expensive operations or implement conditional logic

## API Reference

### Orchestrator Class

```python
orchestrator = Orchestrator(
    model: str,              # LLM model name (e.g., "claude-haiku-5-5", "gemini/gemini-3.5-flash-lite")
    tools: List[Tool],       # List of tool functions decorated with @tool
    timeout: int = 300,      # Maximum execution time in seconds
    provider: str = "litellm", # LLM provider
    api_key: Optional[str] = None,  # API key for the model provider
    chat_mode: bool = True,  # Persist blackboard across run() calls
    log_level: str = "DEBUG", # Minimum log level (DEBUG/INFO/WARNING/ERROR)
    log_callback: Optional[Callable] = None  # Callback for real-time log streaming
)
```

### run() Method

```python
result = orchestrator.run(
    task: str,              # Natural language task description
    inputs: Dict[str, Any], # Input data dictionary
    verbose: bool = False,  # Enable real-time execution logging
    chat_mode: Optional[bool] = None  # Override instance chat_mode for this call
) -> ExecutionResult
```

### Verbose Mode

Pass `verbose=True` to see the full execution pipeline in real time:

```python
result = orchestrator.run(
    task="Analyze the sales data and write a summary report",
    inputs={"sales_data": [100, 150, 200, 180]},
    verbose=True
)
```

This prints each phase as it happens:

```
======================================================================
                            ORCHESTREE
======================================================================

--- TASK ---------------------------------------------------------
Analyze the sales data and write a summary report
  Model: claude-haiku-5-5
  Tools: analyst, writer
  Inputs: sales_data

--- GENERATED BEHAVIOR TREE --------------------------------------
{
  "type": "SEQUENCE",
  "children": [...]
}

--- EXECUTION ----------------------------------------------------
       -> blackboard[sales_data] = [100, 150, 200, 180]  (from user_input)
  [ 1] ActionNode       analyst              OK     2.340s
       -> blackboard[analyst_result] = ...  (from analyst)
  [ 2] ActionNode       writer               OK     1.890s
       -> blackboard[final_answer] = ...  (from writer)
  [ 3] SequenceNode     Sequence             OK     4.231s

--- RESULT -------------------------------------------------------
[the final answer]
======================================================================
  Duration: 5.12s
  Nodes executed: 3
```

If planning or parsing fails, the run stops there and prints why:

```
--- RUN STOPPED ------------------------------------------------------
  Phase: composition
  Error: Failed to generate valid BT after 3 attempts: ... is not a valid model ID

--- RESULT -----------------------------------------------------------
Sorry, I wasn't able to complete your request. ...
```

### Chat Mode

By default, the blackboard persists across successive `run()` calls, enabling multi-turn conversations where later tasks can reference results from earlier ones:

```python
orchestrator = Orchestrator(model="claude-haiku-5-5", tools=[...], chat_mode=True)

# First task - results stored in blackboard
result1 = orchestrator.run(task="Analyze this data", inputs={"data": [1, 2, 3]})

# Second task - can reference previous results
result2 = orchestrator.run(task="Summarize your analysis", inputs={})

# Clear state when needed
orchestrator.reset_chat()
```

For batch or benchmark workloads where each task should be independent, disable chat mode:

```python
orchestrator = Orchestrator(model="claude-haiku-5-5", tools=[...], chat_mode=False)
# Or override per-call:
result = orchestrator.run(task="...", inputs={...}, chat_mode=False)
```

### Structured Logging

Beyond `verbose=True`, Orchestree provides a structured logging system for programmatic access:

```python
# Configure logging at initialization
orchestrator = Orchestrator(
    model="claude-haiku-5-5",
    tools=[...],
    log_level="INFO",  # DEBUG, INFO, WARNING, ERROR
    log_callback=lambda event: print(f"[{event.level}] {event.message}")
)

result = orchestrator.run(task="...", inputs={...})

# Access logs after execution
print(result.show_log(format="text"))   # Human-readable format
print(result.show_log(format="jsonl"))  # Machine-readable JSONL
```

### ExecutionResult

```python
result.answer           # The final answer from the workflow
result.duration         # Execution time in seconds
result.show_bt()        # View the generated behavior tree JSON
result.show_trace()     # View the execution trace (every node tick)
result.show_history()   # View all blackboard writes with source and timestamp
result.show_blackboard() # View the final blackboard state
result.show_log()       # View structured execution log (format="text" or "jsonl")
result.blackboard       # The Blackboard object itself (values, history, trace)
result.phase, result.error  # where a run stopped; "summarization" if only the summary call failed
```

### Agent

Create LLM-powered agents that can be orchestrated as tools:

```python
from orchestree import Agent

architect = Agent(
    name="architect",
    description="Solution architect. Design the system and name the tradeoffs.",
    model="claude-haiku-5-5",  # Optional. Unset uses the Orchestrator model.
    temperature=0.7,      # Optional. Default 0.7.
)

# Use agents like any other tool. This model is the one architect uses.
orchestrator = Orchestrator(
    model="claude-haiku-5-5",
    tools=[architect]
)
```

**Agent parameters:**
- `name`: Tool name in the behavior tree
- `description`: Tool card the planner reads, and the system message for the call
- `model`: Optional. When omitted, the orchestrator that registers the agent supplies it
- `api_key`: Optional. When omitted, the orchestrator's key is used
- `temperature`: Response randomness, 0.0 to 1.0. Default 0.7
- `returns`: Optional output schema, same meaning as on `@tool`

**Agent Handler Signature:**
The created agent tool accepts:
- `task: str` - The task for the agent to perform
- `context: Optional[Dict[str, Any]]` - Optional context from previous steps

## Output Schemas, Exemplars and Plan Validation

All of these are optional; without them the orchestrator behaves as before.

```python
from orchestree import Orchestrator, Exemplar, tool

@tool(
    description="CLIP-ranked candidate windows from bounded frame sampling",
    returns={"status": "ok | not_found",
             "candidates": [{"timestamp": "float seconds", "score": "float"}]},
)
def search_video(video_path: str, query: str) -> dict: ...

orch = Orchestrator(
    model="gemini/gemini-3.8-flash",
    tools=[search_video, ...],
    system_prompt=S,                  # None: built-in BT prompt. "{tools}" marks where the tool block goes
    exemplars="pool.json",            # list[Exemplar] | pool dict | path; inserted before the tools
    exemplar_sampler=None,            # callable(task, exemplars) -> subset; None: all
    answer_instructions='End with "Final Answer: (X)".',  # summarizer answers even on partial/failed runs
    validators=[budget_check],        # extra checks; turns on the built-in PlanValidator
)
result = orch.run(task=..., inputs={"video_path": ...})          # or run(..., plan=fixed_tree)
result.diagnostics()   # phase, status, first failing node + error, failed guards, validation, trace
```

- `returns` is a JSON-like skeleton with type-string leaves (a key ending in
  `?` is optional), or a type string for plain-value tools. The composer prints
  `- search_video(...) -> {status, candidates: [{timestamp, score}]}: ...`.
- Blackboard paths are resolved by one resolver everywhere (parameters,
  `Blackboard.get`, CONDITION keys): `a.b`, `a.0`, `a[0]`, `a[-1]`, `a.length`.
- `PlanValidator` checks node schema, tool names, parameter names, data flow
  (strict vs. branch-dependent keys) and dotted references against `returns`.
  With validation on, errors go back to the planner for repair within
  `max_retries` attempts (`repair=False` disables that). It also warns about an
  `exists` guard that cannot fail: the key is set on every path and every tool
  that writes it declares a value that is never None. With the input values
  known, a parameter that names an input of the wrong type (a file path where
  the tool takes `image: dict`) is an error, so the planner repairs it.
- The built-in planner prompt shows each input as `name: type = preview`
  (`input_preview_chars=80`, 0 for names only). Input values then reach the
  planner model; keys that look like credentials show their type only.
- The summary prompt shows a numeric array of more than 256 numbers
  (`numeric_list_limit`) as its length, shape, range, mean and first values.
- The planner prompt with `system_prompt` is S, the tool block, the exemplar
  block, then the task.
- `answer_instructions` go to the summarizer twice: in its prompt, and as a
  system message. Where they conflict with the prompt's own guidance, they win.
  Where they say nothing, for example about a failed step, that guidance holds.

## Using API Keys

For providers that require API keys (like Google Gemini), pass the `api_key` parameter:

```python
from orchestree import Orchestrator, tool
import os

orchestrator = Orchestrator(
    model="gemini/gemini-3.5-flash-lite",
    tools=[add, double],
    api_key=os.environ.get("GEMINI_API_KEY")
)
```

### Supported Models

Orchestrator supports any model available through [LiteLLM](https://docs.litellm.ai/docs/providers):

- **Anthropic**: `claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-opus-5-5`
- **OpenAI**: `gpt-6-luna`, `gpt-6.2-sol`
- **Google Gemini**: `gemini/gemini-3.5-flash-lite`, `gemini/gemini-3.8-flash`
- **OpenRouter** (one key for all of the above): `openrouter/anthropic/claude-haiku-5.5`, `openrouter/openai/gpt-6-luna`
- **And many more**: See [LiteLLM providers](https://docs.litellm.ai/docs/providers)

Model names change often. These were current in December 2026; check your provider's model list for newer ones.

## Advanced Usage

### Inspecting Generated Workflows

```python
result = orchestrator.run(task="...", inputs={...})

# View the behavior tree structure
import json
print(json.dumps(result.show_bt(), indent=2))

# View execution trace (every node tick in order)
for entry in result.show_trace():
    print(f"{entry['type']:<16} {entry['node']:<20} {entry['status']:<8} {entry['duration']:.3f}s")

# View blackboard write history
for entry in result.show_history():
    print(f"[{entry['source']}] {entry['key']} = {entry['value']}")

# View final blackboard state
print(result.show_blackboard())
```

### Manual Behavior Tree Execution

Execute predefined behavior trees without LLM generation:

```python
from orchestree.runtime.parser import BTParser
from orchestree.runtime.engine import ExecutionEngine
from orchestree.blackboard import Blackboard

bt_json = {
    "type": "SEQUENCE",
    "children": [
        {
            "type": "CONDITION",
            "cond": {"op": "exists", "key": "data"}
        },
        {
            "type": "ACTION",
            "tool": "process",
            "params": {"input": "data"},
            "output_key": "final_answer"
        }
    ]
}

parser = BTParser(tools={"process": process_func})
engine = ExecutionEngine()
blackboard = Blackboard()
blackboard.set("data", "value", source="user")

root = parser.parse(bt_json)
status, trace = engine.execute(root, blackboard)
```

## Running Tests

From a clone of the repository (needs [uv](https://docs.astral.sh/uv/)):

```bash
make install            # once
make test               # unit tests, offline
make check              # lint, type check and unit tests, as CI runs them
make integration_tests  # live model calls; skipped unless the model's API key is set
```

## Project Structure

```
src/orchestree/
├── orchestrator.py    # Orchestrator.run
├── result.py          # ExecutionResult
├── tool.py            # Tool and @tool
├── agent.py           # Agent(name, description)
├── exemplars.py
├── blackboard.py
├── node.py
├── status.py          # NodeStatus, NodeType
├── nodes/             # Sequence, selector, parallel, action, condition
├── planning/          # Composer, prompts, plan validator
├── runtime/           # Parser, engine, summarizer
├── schema.py
├── runlog.py          # ExecutionLog, LogEvent, OrchestratorLogger
├── usage.py
└── mermaid.py
tests/
├── unit_tests/        # offline; no model calls
└── integration_tests/ # live model calls; skipped without an API key
```

## Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│                    Your Code                        │
│  @tool functions + task description + inputs        │
└───────────────────┬─────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────┐
│              Orchestrator (LLM)                     │
│  Generates behavior tree JSON from task             │
└───────────────────┬─────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────┐
│              Parser + Engine                        │
│  JSON → Executable nodes → Execution                │
└───────────────────┬─────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────┐
│               Blackboard                            │
│  Shared state + execution trace + write history     │
└─────────────────────────────────────────────────────┘
```

**Blackboard Pattern**: Nodes read inputs and write outputs to a shared blackboard. Parameters can reference blackboard keys directly, enabling data flow between tools without explicit wiring. Every node tick and blackboard write is recorded for full explainability.

## Why Behavior Trees?

Behavior trees offer several advantages for LLM-generated workflows:

- **Composable**: Small, reusable subtrees combine into complex behaviors
- **Robust**: Built-in support for fallbacks, retries, and error handling
- **Stateful**: Blackboard provides shared memory for multi-step workflows
- **Debuggable**: Tree structure makes execution flow easy to visualize
- **Extensible**: Add new control patterns via custom node types

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and the checks a pull request needs (`make check`). Report vulnerabilities privately, as [SECURITY.md](SECURITY.md) describes.

## Citation

If you use Orchestree in your research, use GitHub's **Cite this repository** button, which reads [CITATION.cff](CITATION.cff).

## License

MIT License (see [LICENSE](LICENSE))

"""
Prompts for the Orchestree execution engine.
"""


def build_bt_generation_prompt(task: str, tools_str: str, blackboard_keys: str) -> str:
    prompt = f"""You are an expert Behavior Tree (BT) designer for tool-using agents.

Your job: produce a robust, modular BT in JSON that accomplishes the TASK using ONLY the available tools and the blackboard.

========================
NODE TYPES
========================

SEQUENCE: Runs children left-to-right. Returns FAILURE on the first child that fails. Use it when one step must finish before the next.

SELECTOR: Tries children left-to-right. Returns SUCCESS on the first child that succeeds. Use it when a later child can still finish the task after an earlier one returns FAILURE.

PARALLEL: Runs all children. Requires "success_policy" and "failure_policy", each ALL or ANY. Use it when no data link and no task order exists between the children.

ACTION: Calls one tool. Requires "tool", "params", and "output_key". The tool name is one of the tools listed below.

CONDITION: Reads the blackboard. Returns SUCCESS if the check holds, FAILURE if it does not.
- Operators: exists, not_exists, equals, not_equals, gt, gte, lt, lte, contains, is_true, is_false
- A condition stands immediately before the first action that would read a key which might be missing.

========================
JSON SCHEMA
========================

SEQUENCE:
{{"type": "SEQUENCE", "children": [ ...nodes... ]}}

SELECTOR:
{{"type": "SELECTOR", "children": [ ...nodes... ]}}

PARALLEL:
{{"type": "PARALLEL", "success_policy": "ALL" | "ANY", "failure_policy": "ALL" | "ANY", "children": [ ...nodes... ]}}

ACTION:
{{"type": "ACTION", "tool": "tool_name", "params": {{...}}, "output_key": "blackboard_key"}}

CONDITION:
{{"type": "CONDITION", "cond": {{"op": "exists", "key": "blackboard_key"}}}}

A child of a control node is a whole tree. SEQUENCE, SELECTOR, and PARALLEL nest inside one another whenever the facts below require it. There is no depth limit.

========================
HOW THE TREE IS BUILT
========================

A behavior tree is the data dependencies of this task, written in the node types. An action is there because some part of the task needs a value that is not already on the blackboard, and one registered tool writes that value. The link between two actions is "this parameter is that output key." A parameter is a literal, a blackboard key, or key.field, and that key already exists on the path that reaches the action.

A sequence is a chain of those links, and it is also an order the task itself demands. Two tools with no shared key stay in a sequence when one must finish before the other. They sit side by side under a parallel only when neither a data link nor the task orders them. That parallel sits under the sequence that wrote the key they share. Nesting is how these facts compose. A fallback can contain an ordered pipeline, and that pipeline can contain a parallel. Add a control node only when a fact at that point requires it.

A condition is there because a key might be missing. It stands immediately before the first action that would read that key. A selector is there because a child can return failure, including a tool that failed outright or returned a status its tool card lists under "Fails", and a later child can still finish the task. The selector tries children until one returns success. A condition and a selector stack. The condition guards a missing key. The selector chooses another way through when a node fails.

A key written inside only one branch of a selector is certain after the selector only when every branch writes it. Otherwise it is only possible, and a later read wants a condition. The same holds for a parallel whose success_policy is ANY: keys its branches wrote are only possible afterwards. success_policy ALL makes those keys certain for a later node. failure_policy ANY means one failing branch fails the group. failure_policy ALL means the group fails only when every branch fails.

Writing {{key}} inside a query string is the same link as a parameter. The value is already on the blackboard, and it is placed inside the string.

The root is whichever fact is outermost. A sequence, when any link or any required order remains. A selector, when the whole task has a second way through. A single action, when the blackboard already holds every input. Each output_key is unique, so a later write does not hide an earlier one.

========================
AVAILABLE TOOLS
========================
{tools_str}

========================
AVAILABLE BLACKBOARD KEYS
========================
{blackboard_keys}

========================
TASK
========================
{task}

Now reason through the task, then output the Behavior Tree JSON.

<reasoning>
Step 1 — Name the values:
  [What does the task need that is not already on the blackboard? Which one tool writes each value?]

Step 2 — Draw the links:
  [Which parameter is which output key? Which order does the task demand even with no shared key?
   Which actions have neither a data link nor a required order, and so sit side by side under a parallel?
   Where does one fact contain another, so the tree nests?]

Step 3 — Name the failures:
  [Which key might be missing, and where does the condition stand?
   Where can a node return failure and a later child still finish the task?
   After each selector, which keys does every branch write?
   For each parallel, must a later node read what a branch wrote? ALL makes those keys certain. ANY leaves them only possible, so the later read wants a condition.]

Step 4 — Choose the root:
  [A sequence when any link or any required order remains. A selector when the whole task has a second way through. A single action when the blackboard already holds every input.]

Step 5 — Check the path:
  [Does every parameter name a key that exists on the path that reaches it?
   Is each output_key unique? Does any query string place a blackboard value with {{key}}?]
</reasoning>

Then output ONLY valid JSON. No markdown, no commentary after the JSON."""

    return prompt


_TOOLS_HEADING = "========================\nAVAILABLE TOOLS\n========================\n"


CONTRACTS_SECTION = """========================
NODE CONTRACTS
========================

An ACTION may carry "ensures": a list of conditions, written as in a CONDITION's "cond", that must hold right after the action writes its result. "$out" names the action's own output key, so "$out.status" is a field of its result. If any clause does not hold, the action returns FAILURE and its result stays on the blackboard, so a SELECTOR above it tries its next child.

Write a clause for what a later step relies on: a status that must be ok, a list that must not be empty, a number that must lie in a range. A clause must be able to fail. "exists" on a result object always holds and checks nothing.

Clauses and conditions may also use: between (value [low, high]), len_gt (length greater than value), matches (value is a regular expression).

ACTION with ensures:
{"type": "ACTION", "tool": "tool_name", "params": {...}, "output_key": "blackboard_key", "ensures": [{"op": "equals", "key": "$out.status", "value": "ok"}, {"op": "len_gt", "key": "$out.items", "value": 0}]}"""


def insert_before_tools(prompt: str, block: str) -> str:
    """`block` inserted before the built-in prompt's tool heading."""
    at = prompt.index(_TOOLS_HEADING)
    return prompt[:at] + block.rstrip() + "\n\n" + prompt[at:]


def build_bt_prompt_with_exemplars(task: str, tools_str: str, blackboard_keys: str,
                                   exemplar_block: str) -> str:
    """The built-in prompt with `exemplar_block` inserted before the tools.

    The construction argument stays. Exemplars are the only concrete tasks.
    """
    prompt = build_bt_generation_prompt(task, tools_str, blackboard_keys)
    return insert_before_tools(prompt, exemplar_block)


_NODE_TYPES_HEADING = "========================\nNODE TYPES\n========================\n"


def tree_rules() -> str:
    """The built-in prompt's node types, JSON schema and construction rules, unchanged."""
    prompt = build_bt_generation_prompt("", "", "")
    return prompt[prompt.index(_NODE_TYPES_HEADING):prompt.index(_TOOLS_HEADING)].rstrip()


def build_growth_prompt(task: str, tree: str, failed: str, goal: list[str], key: str,
                        later_reads: list[str], avoid: str, blackboard: str, tools_str: str,
                        contracts: bool = False) -> str:
    """The prompt that asks the planner for a subtree replacing a failed node.

    The subtree must write `key` so that every line of `goal` holds; the
    library checks the goal after the subtree runs.
    """
    reads = (f"Later steps read: {', '.join(later_reads)}. The action that writes \"{key}\" must "
             "use a tool whose result has those fields." if later_reads
             else "No later step reads a field of it.")
    goal_text = "\n".join(f"- {g}" for g in goal) if goal else f'- "{key}" is written'
    contract_block = f"\n\n{CONTRACTS_SECTION}" if contracts else ""
    return f"""You are an expert Behavior Tree (BT) designer for tool-using agents. A behavior tree you can see below ran and failed at one node. Write a subtree that takes that node's place and reaches the same goal another way.

{tree_rules()}{contract_block}

========================
TASK
========================
{task}

========================
THE TREE AS IT RAN
========================
{tree}

========================
WHAT FAILED
========================
{failed}

The goal: write the blackboard key "{key}" so that
{goal_text}
{reads}

========================
BLACKBOARD NOW
========================
{blackboard}

========================
AVAILABLE TOOLS
========================
{tools_str}

========================
RULES FOR THE SUBTREE
========================
- Every path through the subtree that succeeds writes "{key}": the last action on it has "output_key": "{key}".
- Use what is already on the blackboard. Nodes that already ran do not run again.
- Do not repeat the failed call: {avoid}.
- Every other output_key is a new name that is not on the blackboard yet.
- After your subtree runs, the library checks the goal. A subtree that does not reach it fails.

Reason briefly about why the node failed and what else could reach the goal, then output ONLY the subtree JSON."""

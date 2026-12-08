import json
import time
from collections.abc import Callable, Sequence
from typing import Any

from .agent import Agent
from .blackboard import Blackboard
from .exemplars import load_exemplars
from .planning.composer import BTComposer
from .planning.validator import PlanValidator
from .result import ExecutionResult
from .runlog import ExecutionLog, LogEvent, OrchestratorLogger, Phase
from .runtime.engine import ExecutionEngine
from .runtime.parser import BTParser
from .runtime.summarizer import ResponseSummarizer
from .tool import Tool


def _as_tools(
    items: Sequence[Tool | Agent],
    model: str,
    api_key: str | None,
) -> dict[str, Tool]:
    """Turn each Tool or Agent into a registered tool.

    An Agent with no model of its own takes ``model`` and ``api_key``.
    """
    registered: dict[str, Tool] = {}
    for item in items:
        if isinstance(item, Agent):
            tool = item.to_tool(model=model, api_key=api_key)
        elif isinstance(item, Tool):
            tool = item
        else:
            raise TypeError(
                "Each entry in tools must be a Tool or an Agent, "
                f"got {type(item).__name__}"
            )
        registered[tool.name] = tool
    return registered


class Orchestrator:
    def __init__(
        self,
        model: str,
        tools: Sequence[Tool | Agent],
        timeout: int = 300,
        provider: str = "litellm",
        api_key: str | None = None,
        log_level: str = "DEBUG",
        log_callback: Callable[[LogEvent], None] | None = None,
        chat_mode: bool = False,
        system_prompt: str | None = None,
        exemplars=None,
        exemplar_sampler: Callable | None = None,
        exemplar_renderer: Callable | None = None,
        answer_instructions: str | None = None,
        validate: bool = False,
        validators: list[Callable] | None = None,
        repair: bool = True,
        max_retries: int = 3,
        strict_paths: bool = False,
        input_preview_chars: int = 80,
        numeric_list_limit: int = 256,
    ):
        """Initialize Orchestrator.

        Args:
            model: LLM model to use
            tools: Tool objects from @tool, or Agent objects. An Agent with no
                model of its own uses this orchestrator's model and api_key.
            timeout: Execution timeout in seconds
            provider: LLM provider (default: litellm)
            api_key: API key for LLM provider
            log_level: Minimum log level (DEBUG/INFO/WARNING/ERROR)
            log_callback: Optional callback function for real-time log streaming
            chat_mode: If True, the blackboard persists across successive run()
                calls so later tasks can read earlier results. The default is
                False: every run() uses a fresh blackboard. Override per call
                with run(..., chat_mode=...).
            system_prompt: The planner's instructions S (None: built-in prompt).
                The planner prompt is S, the tool block (signatures + returns),
                the exemplar block, then the task.
            exemplars: list[Exemplar], a pool dict, or a path to pool.json.
                They replace the built-in worked examples.
            exemplar_sampler: callable(task, exemplars) -> subset; None: all.
            exemplar_renderer: callable(exemplar, number) -> text.
            answer_instructions: Answer format the summarizer must follow; it
                then answers even when execution was partial or failed.
            validate: Run the built-in PlanValidator on every composed tree.
            validators: Extra checks after the built-in ones, each
                callable(bt, tools) -> errors or (errors, warnings). Giving any
                turns validation on.
            repair: Send validation errors back to the planner for repair,
                within max_retries composition attempts.
            max_retries: Composition attempts (parse failures and repairs).
            strict_paths: An ACTION parameter that is a path into an existing
                blackboard key but does not resolve fails the node, naming
                what exists, instead of passing the path on as literal text.
            input_preview_chars: The planner sees each input as "name: type =
                preview", cut to this many characters; 0 shows names only. Input
                values then reach the planner model, as tool outputs already
                reach the summarizer; keys that look like credentials show
                their type only.
            numeric_list_limit: In the summary prompt, a list of more than this
                many numbers (audio samples, pixel rows) is shown as its length,
                range, mean and first few items; 0 shows every list in full.
        """
        if not model:
            raise ValueError("Model name cannot be empty")
        if not tools:
            raise ValueError("Tools list cannot be empty")

        self.model = model
        self.tools = _as_tools(tools, model, api_key)
        self.timeout = timeout
        self._api_key = api_key
        self.log_level = log_level
        self.log_callback = log_callback
        self.chat_mode = chat_mode

        self.max_retries = max_retries
        self.exemplars = load_exemplars(exemplars)
        self.validator = (PlanValidator(self.tools, extra=validators)
                          if validate or validators else None)

        self.composer = BTComposer(model=model, api_key=api_key,
                                   system_prompt=system_prompt, exemplars=self.exemplars,
                                   exemplar_sampler=exemplar_sampler,
                                   exemplar_renderer=exemplar_renderer,
                                   validator=self.validator, repair=repair,
                                   input_preview_chars=input_preview_chars)
        self.parser = BTParser(tools=self.tools, strict_paths=strict_paths)
        self.engine = ExecutionEngine(timeout=timeout)
        self.summarizer = ResponseSummarizer(model=model, provider=provider, api_key=api_key,
                                             answer_instructions=answer_instructions,
                                             numeric_list_limit=numeric_list_limit)

        self._chat_history: list[dict[str, str]] = []
        self._blackboard: Blackboard | None = None

    def run(
        self,
        task: str,
        inputs: dict[str, Any],
        verbose: bool = False,
        chat_mode: bool | None = None,
        plan: dict | None = None,
        planning_task: str | None = None
    ) -> ExecutionResult:
        """Execute a task using behavior tree composition and execution.

        Args:
            task: The task description
            inputs: Input data for the task
            verbose: Whether to print execution details to console (legacy support)
            chat_mode: Optional per-call override of the instance-level
                chat_mode. When None (default), the instance setting is used.
                When False, this call runs against a fresh local blackboard
                and does not read or mutate the instance's persistent state.
            plan: A fixed behavior tree to execute instead of composing one.
                It is validated (when validation is on) but never repaired.
            planning_task: What the composer plans from, when it should differ
                from what the summarizer answers (e.g. an exemplar pool's
                current-problem format). Defaults to task.

        Returns:
            ExecutionResult with answer, logs, and execution details
        """
        if not task or not task.strip():
            raise ValueError("Task cannot be empty")

        effective_chat_mode = self.chat_mode if chat_mode is None else chat_mode

        # Create execution log and logger for this run
        execution_log = ExecutionLog()
        logger = OrchestratorLogger(
            execution_log=execution_log,
            level=self.log_level,
            callback=self.log_callback
        )

        # Keep verbose printing for backward compatibility
        _log = self._make_logger(verbose)
        start_time = time.time()

        def _log_stopped(phase: str, error: Exception, answer: object, duration: float) -> None:
            _log("section", "RUN STOPPED")
            _log("kv", "Phase", phase)
            _log("kv", "Error", str(error))
            _log("section", "RESULT")
            _log("text", str(answer))
            _log("divider")
            _log("kv", "Duration", f"{duration:.2f}s")

        # --- Phase 1: Generate BT ---
        logger.set_phase(Phase.INIT)
        logger.info(
            event_type="run_started",
            message=f"Starting task execution: {task[:100]}...",
            data={
                "task": task,
                "model": self.model,
                "tools": list(self.tools.keys()),
                "inputs": list(inputs.keys())
            }
        )

        _log("header", "ORCHESTREE")
        _log("section", "TASK")
        _log("text", task)
        _log("kv", "Model", self.model)
        _log("kv", "Tools", ", ".join(self.tools.keys()))
        _log("kv", "Inputs", ", ".join(f"{k}" for k in inputs))

        logger.set_phase(Phase.COMPOSITION)
        validation, attempts = None, []
        try:
            if plan is not None:
                bt_json = plan
                if self.validator is not None:
                    validation = self.validator.validate(plan, initial_keys=list(inputs.keys()),
                                                         inputs=inputs)
            else:
                bt_json = self.composer.generate_bt(
                    planning_task or task,
                    self.tools,
                    input_keys=list(inputs.keys()),
                    max_retries=self.max_retries,
                    logger=logger,
                    inputs=inputs,
                )
                validation, attempts = self.composer.last_report, self.composer.last_attempts
        except Exception as e:  # noqa: BLE001  planning errors become a result
            logger.error(
                event_type="composition_failed",
                message=f"Failed to generate behavior tree: {e!s}"
            )
            # Use summarizer to explain the error
            answer = self.summarizer.summarize_error(
                query=task,
                error=str(e),
                phase="planning",
                logger=logger
            )
            duration = time.time() - start_time
            _log_stopped("composition", e, answer, duration)
            execution_log.finalize()
            return ExecutionResult(
                answer=answer,
                duration=duration,
                bt_json={},
                trace=[],
                blackboard=Blackboard(),
                execution_log=execution_log,
                phase="composition",
                error=str(e),
                attempts=list(self.composer.last_attempts),
            )

        _log("section", "GENERATED BEHAVIOR TREE")
        _log("json", bt_json)

        # --- Phase 2: Parse & Execute ---
        logger.set_phase(Phase.PARSING)
        try:
            root_node = self.parser.parse(bt_json, logger=logger)
        except Exception as e:  # noqa: BLE001  parse errors become a result
            logger.error(
                event_type="parsing_failed",
                message=f"Failed to parse behavior tree: {e!s}"
            )
            answer = self.summarizer.summarize_error(
                query=task,
                error=str(e),
                phase="parsing",
                logger=logger
            )
            duration = time.time() - start_time
            _log_stopped("parsing", e, answer, duration)
            execution_log.finalize()
            return ExecutionResult(
                answer=answer,
                duration=duration,
                bt_json=bt_json,
                trace=[],
                blackboard=Blackboard(),
                execution_log=execution_log,
                phase="parsing",
                error=str(e),
                validation=validation,
                attempts=attempts,
            )

        _log("section", "EXECUTION")
        step_counter = [0]

        def on_trace(entry):
            step_counter[0] += 1
            status_icon = {"success": "OK", "failure": "FAIL", "running": "..."}
            icon = status_icon.get(entry["status"], "?")
            print(
                f"  [{step_counter[0]:>2}] {entry['type']:<16} "
                f"{entry['node']:<20} "
                f"{icon:<6} {entry['duration']:.3f}s"
            )

        def on_set(key, value, source):
            preview = str(value)
            if len(preview) > 80:
                preview = preview[:77] + "..."
            print(f"       -> blackboard[{key}] = {preview}  (from {source})")

        if effective_chat_mode:
            # Chat mode: reuse the persistent instance-level blackboard so
            # state (history, trace, values) carries across successive runs.
            if self._blackboard is None:
                self._blackboard = Blackboard(
                    on_trace=on_trace if verbose else None,
                    on_set=on_set if verbose else None,
                    logger=logger
                )
            else:
                self._blackboard._on_trace = on_trace if verbose else None
                self._blackboard._on_set = on_set if verbose else None
                self._blackboard._logger = logger
            blackboard = self._blackboard
        else:
            # Stateless mode: use a fresh local blackboard that is NOT stored
            # on self. Guarantees that no values (including final_answer,
            # trace, or history) leak into subsequent runs.
            blackboard = Blackboard(
                on_trace=on_trace if verbose else None,
                on_set=on_set if verbose else None,
                logger=logger
            )

        logger.debug(
            event_type="inputs_loaded",
            message=f"Loading {len(inputs)} input(s) to blackboard",
            data={"inputs": {k: str(v)[:200] for k, v in inputs.items()}}
        )

        for key, value in inputs.items():
            blackboard.set(key, value, source="user_input")

        logger.set_phase(Phase.EXECUTION)
        status, trace = self.engine.execute(root_node, blackboard, logger=logger)
        duration = time.time() - start_time

        # Store for external inspection (e.g. UI) even if execution fails
        self._last_bt_json = bt_json
        self._last_trace = trace

        # --- Phase 3: Result ---
        # Check if there's a final_answer in the blackboard (backward compatibility)
        # If not, use the summarizer to generate a response from leaf node outputs
        # if blackboard.has("final_answer"):
        #     answer = blackboard.get("final_answer")
        #     logger.info(
        #         event_type="final_answer_found",
        #         message="Using explicit final_answer from blackboard",
        #         data={"answer": str(answer)[:200]}
        #     )
        # else:
        logger.set_phase(Phase.SUMMARIZATION)
        _log("section", "SUMMARIZING RESULTS")

        # Use the summarizer to generate a response
        answer = self.summarizer.summarize(
            query=task,
            blackboard=blackboard,
            execution_status=status.value,
            logger=logger
        )
        # The tree ran and its trace is complete; only the summary call failed,
        # and the answer is the plain-text fallback.
        summary_error = self.summarizer.last_error

        _log("section", "RESULT")
        _log("text", str(answer))
        _log("divider")
        _log("kv", "Duration", f"{duration:.2f}s")
        _log("kv", "Nodes executed", str(len(trace)))

        # Finalize execution log
        execution_log.finalize()
        logger.info(
            event_type="run_completed",
            message=f"Task execution completed successfully in {duration:.2f}s",
            data={
                "duration": duration,
                "nodes_executed": len(trace),
                "status": status.value
            }
        )

        return ExecutionResult(
            answer=answer,
            duration=duration,
            bt_json=bt_json,
            trace=trace,
            blackboard=blackboard,
            execution_log=execution_log,
            phase="summarization" if summary_error else "execution",
            error=summary_error,
            status=status.value,
            validation=validation,
            attempts=attempts,
        )

    def chat(
        self,
        message: str,
        inputs: dict[str, Any] | None = None,
        verbose: bool = False
    ) -> str:
        """Execute a task directly. This is now a simple pass-through to run().

        Args:
            message: The task description.
            inputs: Blackboard inputs for the task.
            verbose: Whether to print BT execution details.

        Returns:
            The task result as a string.
        """
        if inputs is None:
            inputs = {}

        result = self.run(message, inputs, verbose=verbose)
        return str(result.answer)

    def reset_chat(self):
        """Clear conversation history and blackboard state."""
        self._chat_history = []
        self._blackboard = None

    def draw(self, task: str, inputs: dict[str, Any]) -> str:
        """Generate the behavior tree and return it as a Mermaid flowchart string.

        Does NOT execute any tools. Useful for inspecting the LLM-generated plan
        before running it.
        """
        if not task or not task.strip():
            raise ValueError("Task cannot be empty")

        bt_json = self.composer.generate_bt(task, self.tools, input_keys=list(inputs.keys()),
                                            max_retries=self.max_retries, inputs=inputs)
        root_node = self.parser.parse(bt_json)

        from orchestree.mermaid import bt_to_mermaid
        return bt_to_mermaid(root_node)

    @staticmethod
    def _make_logger(verbose: bool):
        def _log(kind, *args):
            if not verbose:
                return
            w = 70
            if kind == "header":
                print(f"\n{'=' * w}")
                print(f"{args[0]:^{w}}")
                print(f"{'=' * w}")
            elif kind == "section":
                label = args[0]
                print(f"\n--- {label} {'-' * max(0, w - len(label) - 5)}")
            elif kind == "text":
                print(args[0])
            elif kind == "json":
                print(json.dumps(args[0], indent=2))
            elif kind == "kv":
                print(f"  {args[0]}: {args[1]}")
            elif kind == "divider":
                print(f"{'=' * w}")
        return _log


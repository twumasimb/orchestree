"""Per-call token usage, collected per question for cost ablations.

Every model call site reports one entry through `record`. Collection is off
until `enable()` so scripts that never drain (exemplar generation, tests) do
not accumulate entries. The runner calls `reset()` before a question and
`drain()` after it, and stores the list on that question's record.

Counts are the provider's own numbers, unchanged:
  input      prompt tokens (all modalities)
  output     generated tokens as the provider reports them. Gemini's native
             API excludes thinking from this; litellm's Gemini mapping includes it.
  reasoning  thinking tokens, when reported
  cached     prompt tokens served from cache, when reported
  total      the provider's total
"""
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar

_LOCK = threading.Lock()
_CALLS: list = []
_ENABLED = False
_TOOL: ContextVar = ContextVar("orchestree_usage_tool", default=None)


def enable(on: bool = True) -> None:
    global _ENABLED
    _ENABLED = on


def reset() -> None:
    with _LOCK:
        _CALLS.clear()


def drain() -> list:
    """Entries since the last reset/drain, oldest first; clears them."""
    with _LOCK:
        calls = list(_CALLS)
        _CALLS.clear()
    return calls


@contextmanager
def in_tool(name: str):
    """Attribute calls made inside this block to tool `name`."""
    token = _TOOL.set(name)
    try:
        yield
    finally:
        _TOOL.reset(token)


def record(role: str, model: str, *, input=None, output=None, reasoning=None,
           cached=None, total=None, seconds=None, **extra) -> None:
    if not _ENABLED:
        return
    entry = {"role": role, "tool": _TOOL.get(), "model": model, "input": input,
             "output": output, "reasoning": reasoning, "cached": cached, "total": total}
    if seconds is not None:
        entry["seconds"] = round(seconds, 3)
    entry.update(extra)
    with _LOCK:
        _CALLS.append(entry)


def _get(obj, name):
    if obj is None:
        return None
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def from_litellm(role: str, model: str, response, started: float | None = None) -> None:
    """Record a litellm ModelResponse. Never raises: usage must not fail a call."""
    try:
        usage = _get(response, "usage")
        record(role, model,
               input=_get(usage, "prompt_tokens"),
               output=_get(usage, "completion_tokens"),
               reasoning=_get(_get(usage, "completion_tokens_details"), "reasoning_tokens"),
               cached=_get(_get(usage, "prompt_tokens_details"), "cached_tokens"),
               total=_get(usage, "total_tokens"),
               seconds=None if started is None else time.monotonic() - started)
    except Exception:  # noqa: BLE001, S110  usage must not fail the call
        pass


def from_gemini(role: str, model: str, response, started: float | None = None) -> None:
    """Record a google-genai GenerateContentResponse, with input tokens by modality."""
    try:
        meta = _get(response, "usage_metadata")
        by_modality = {}
        for part in _get(meta, "prompt_tokens_details") or []:
            modality = _get(part, "modality")
            key = (getattr(modality, "name", None) or str(modality)).lower()
            by_modality[key] = by_modality.get(key, 0) + (_get(part, "token_count") or 0)
        record(role, model,
               input=_get(meta, "prompt_token_count"),
               output=_get(meta, "candidates_token_count"),
               reasoning=_get(meta, "thoughts_token_count"),
               cached=_get(meta, "cached_content_token_count"),
               total=_get(meta, "total_token_count"),
               seconds=None if started is None else time.monotonic() - started,
               input_by_modality=by_modality or None)
    except Exception:  # noqa: BLE001, S110  usage must not fail the call
        pass


def totals(calls: list) -> dict:
    """Sums per role ('tool' entries keyed 'tool:<name>'), plus 'all'."""
    out = {}
    fields = ("input", "output", "reasoning", "cached", "total")
    for call in calls:
        keys = ["all", call["role"] if not call.get("tool") else f"{call['role']}:{call['tool']}"]
        for key in keys:
            bucket = out.setdefault(key, {"calls": 0, **{f: 0 for f in fields}})
            bucket["calls"] += 1
            for f in fields:
                bucket[f] += call.get(f) or 0
    return out

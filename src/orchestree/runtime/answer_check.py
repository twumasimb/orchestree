"""Answer-step verification: the answer cites what it rests on, and a program checks it.

With Orchestrator(verify_answers=True) the answer step writes, before its
answer, a fenced JSON block:

    {"answer": "3", "status": "answered",
     "citations": [{"key": "jacket", "quote": "REGATTA"}],
     "computations": [{"expr": "14 * 2", "value": 28}],
     "conflicts": []}

verify_answer() then checks, in order:

  1. block       the block is there and parses
  2. status      the answer step did not mark the answer unresolved
  3. cited       at least one tool output is cited (inputs do not count)
  4. citation    each cited key is on the blackboard, written by a step that ran
                 or given as an input ("node → key", as the outputs are listed, names key)
  5. quote       each quote appears in the cited value (case and spacing
                 ignored; numbers compared as numbers)
  6. contract    each cited output's node met its contract: a FAILURE line
                 (a declared failure status, a tool check, an ensures) cannot
                 support an answer
  7. compute     each computation recomputes to its stated value (rounding to the
                 digits stated is accepted), with every operand found in a cited
                 quote, a cited value or the task, or a unit constant (100, 60,
                 3600, 1000)
  8. conflicts   the answer step reported no conflicting evidence
  9. caller      each verifier the caller registered:
                 fn(task, answer, citations, blackboard) -> None | reason

The answer is "verified" when every check holds, else "unresolved" with the
reasons. The answer text is returned either way, without the block.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
import unicodedata
from collections.abc import Callable, Iterable
from typing import Any

from ..blackboard import Blackboard, split_path
from ..verification import ClauseResult, VerificationReport, preview

CITATION_INSTRUCTIONS = """Before your answer, write one fenced JSON block that states what the answer rests on:
```json
{"answer": "<the answer, short>",
 "status": "answered" or "unresolved",
 "citations": [{"key": "<an output key, as shown after the arrow above>", "quote": "<text or number copied exactly from that output>"}],
 "computations": [{"expr": "<arithmetic on cited numbers, e.g. 14 * 2>", "value": <its result>}],
 "conflicts": ["<two outputs that disagree, if any>"]}
```
Cite every output the answer depends on. Copy each quote exactly from the cited output; do not paraphrase it. An output on a FAILURE line cannot support the answer. Put any arithmetic in computations, using only numbers from the outputs or the query. If the outputs do not support an answer, set status to "unresolved" and say what is missing. Then write your answer."""

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)```", re.DOTALL)
# A comma groups thousands only before exactly three digits: "1,200" is one
# number, "1,2" is two.
_NUMBER_RE = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?")
_SOURCE_INPUT = "user_input"


# ------------------------------------------------------------------ parsing

def split_answer(text: str) -> tuple[dict | None, str, str | None]:
    """(block, answer text without the block, parse error or None).

    The block is the first fenced JSON object with "citations" or "answer";
    without a fence, the first such bare JSON object.
    """
    if not isinstance(text, str):
        return None, str(text), "the answer is not text"
    for match in _FENCE_RE.finditer(text):
        try:
            block = json.loads(match.group(1))
        except json.JSONDecodeError as exc:
            if '"citations"' in match.group(1):
                rest = (text[:match.start()] + text[match.end():]).strip()
                return None, rest, f"the citation block is not valid JSON: {exc}"
            continue
        if isinstance(block, dict) and ("citations" in block or "answer" in block):
            return block, (text[:match.start()] + text[match.end():]).strip(), None
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            block, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(block, dict) and "citations" in block:
            return block, (text[:i] + text[end:]).strip(), None
    return None, text.strip(), "no citation block"


# --------------------------------------------------------------- matching

def normalize(text: Any) -> str:
    """Case, Unicode form, quotes and runs of whitespace do not matter."""
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace(
        "”", '"')
    return re.sub(r"\s+", " ", text).strip()


def _leaves(value: Any, out: list) -> list:
    if isinstance(value, dict):
        for k, v in value.items():
            out.append(str(k))
            _leaves(v, out)
    elif isinstance(value, (list, tuple, set)):
        for v in value:
            _leaves(v, out)
    elif value is not None:
        out.append(str(value))
    return out


def _as_number(text: Any) -> float | None:
    cleaned = str(text).strip().strip("\"'").replace(",", "")
    try:
        number = float(cleaned)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def numbers_in(value: Any) -> list[float]:
    """Every number in a value: numeric leaves, and numbers written in its text."""
    found: list[float] = []

    def walk(v):
        if isinstance(v, bool):
            return
        if isinstance(v, (int, float)):
            found.append(float(v))
        elif isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple, set)):
            for x in v:
                walk(x)
        elif isinstance(v, str):
            for m in _NUMBER_RE.findall(v):
                n = _as_number(m)
                if n is not None:
                    found.append(n)
    walk(value)
    return found


def _same(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)


def quote_in(quote: Any, value: Any) -> bool:
    """Whether the quote appears in the value (text ignoring case and spacing; numbers as numbers)."""
    if isinstance(quote, (int, float)) and not isinstance(quote, bool):
        return any(_same(float(quote), n) for n in numbers_in(value))
    text = normalize(quote).strip("\"'")
    if not text:
        return False
    # The answer step sees each output as str(value) (a dict prints as
    # {'answer': '2', ...}), so a quote copied from that form must match too,
    # as must the bare leaf values.
    haystack = normalize(" \n ".join(_leaves(value, [])))
    if text in haystack or text in normalize(str(value)):
        return True
    number = _as_number(text)
    return number is not None and any(_same(number, n) for n in numbers_in(value))


# ------------------------------------------------------------ computation

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv}


def safe_eval(expr: str) -> tuple[float, list[float]]:
    """Evaluate + - * / on numbers and parentheses. Returns (value, operands).

    Anything else (names, calls, powers) raises ValueError.
    """
    operands: list[float] = []

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            operands.append(float(node.value))
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = ev(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](ev(node.left), ev(node.right))
        raise ValueError(f"only numbers, + - * / and parentheses are allowed, found "
                         f"{type(node).__name__}")

    try:
        tree = ast.parse(str(expr).replace(",", ""), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"not an arithmetic expression: {exc.msg}") from None
    try:
        return ev(tree), operands
    except ZeroDivisionError:
        raise ValueError("division by zero") from None


# ----------------------------------------------------------------- checks

_ARROWS = ("\u2192", "->", "=>")
# Unit conversions a computation may use without citing them: percent, time, thousands.
CONSTANTS = (100.0, 60.0, 3600.0, 1000.0)


def citation_key(raw: Any) -> str:
    """The blackboard key a citation names. The outputs are listed as
    "[STATUS] node → key: value", and a model may copy "node → key" or quote
    the key; both name `key`."""
    key = str(raw).strip().strip("`'\"").strip()
    for arrow in _ARROWS:
        if arrow in key:
            key = key.rsplit(arrow, 1)[1].strip()
    return key.rstrip(":").strip()


def _decimals(stated: Any) -> int | None:
    """Digits after the point in a stated number ('0.8333' -> 4), None if not written out."""
    text = str(stated).strip()
    if re.fullmatch(r"-?\d+(\.\d+)?", text.replace(",", "")):
        return len(text.split(".", 1)[1]) if "." in text else 0
    return None


def matches_stated(computed: float, stated: Any) -> bool:
    """The stated value equals the computed one, or is it rounded to the digits stated
    (0.8333 or 0.83 for 5/6; 83 for 500/6). The stated value must keep at least two
    significant digits, so 1 does not pass for 0.6."""
    number = _as_number(stated) if not isinstance(stated, (int, float)) else float(stated)
    if number is None:
        return False
    if _same(computed, number):
        return True
    places = _decimals(stated)
    if places is None:
        return False
    rounded = abs(computed - number) <= 0.5 * 10 ** -places + 1e-12
    return rounded and abs(number) >= 10 ** (1 - places)


def _writers(blackboard: Blackboard) -> dict[str, dict]:
    """For each key, who wrote its current value: {"source", "entry"} where entry is
    the ACTION trace entry of that node (or None for an input)."""
    trace = blackboard.get_trace()
    last: dict[str, dict] = {}
    for h in blackboard.get_history():
        if h.get("action") == "set":
            last[h["key"]] = h
    out = {}
    for key, h in last.items():
        entry = None
        if h["source"] != _SOURCE_INPUT:
            seq = h.get("seq", 0)
            for e in trace:
                if e["node"] == h["source"] and e["type"] == "ActionNode" and e.get("seq", 0) > seq:
                    entry = e
                    break
        out[key] = {"source": h["source"], "entry": entry}
    return out


def verify_answer(task: str, text: str, blackboard: Blackboard,
                  verifiers: Iterable[Callable] = (),
                  report: VerificationReport | None = None) -> tuple[str, VerificationReport]:
    """Check an answer step's reply against the blackboard. See the module docstring.

    report: node checks gathered so far; the answer checks are appended to it.
    Returns (answer text without the block, report with answer_status set).
    """
    report = report if report is not None else VerificationReport()
    results: list[ClauseResult] = []

    def add(name: str, held: bool, message: str = "", seen=None, source: str = "library"):
        results.append(ClauseResult(kind="answer", name=name, held=held, seen=seen,
                                    message="" if held else message, source=source))

    block, answer_text, error = split_answer(text)
    citations: list = []
    if block is None:
        add("block", False, f"citations missing: {error}")
    else:
        add("block", True)
        report.claimed_answer = block.get("answer")
        raw = block.get("citations")
        citations = raw if isinstance(raw, list) else []
        report.citations = citations
        computations, conflicts = block.get("computations"), block.get("conflicts")
        report.computations = computations if isinstance(computations, list) else []
        report.conflicts = conflicts if isinstance(conflicts, list) else []
        status = str(block.get("status", "answered")).strip().lower()
        add("status", status != "unresolved", "the answer step marked the answer unresolved",
            seen=status)
        _check_citations(task, citations, blackboard, report, add)
        stated = [c for c in report.conflicts if c]
        add("conflicts", not stated,
            "the answer step reported conflicting evidence: " + "; ".join(map(str, stated)),
            seen=stated or None)

    claimed = report.claimed_answer if report.claimed_answer is not None else answer_text
    for verifier in verifiers:
        name = getattr(verifier, "__name__", type(verifier).__name__)
        try:
            verdict = verifier(task, claimed, citations, blackboard)
        except Exception as exc:  # noqa: BLE001  a broken verifier does not verify
            verdict = f"verifier {name} raised {type(exc).__name__}: {exc}"
        held = verdict is None or verdict is True or verdict == ""
        add(name, held, verdict if isinstance(verdict, str) else f"verifier {name} returned "
            f"{verdict!r}", source="caller")

    report.results.extend(results)
    report.answer_status = "verified" if all(r.held for r in results) else "unresolved"
    return answer_text, report


def _check_citations(task, citations, blackboard, report, add) -> None:
    writers = _writers(blackboard)
    tool_cited = 0
    cited_values: list = []
    cited_quotes: list = []
    for i, citation in enumerate(citations):
        if not isinstance(citation, dict) or "key" not in citation:
            add(f"citation {i + 1}", False, f"citation {i + 1} has no key: {preview(citation, 80)!r}")
            continue
        key = citation_key(citation["key"])
        quote = citation.get("quote")
        if not blackboard.has(key):
            add(f"citation {key}", False, f"cites '{key}', which is not on the blackboard")
            continue
        try:
            root = split_path(key)[0] if key not in writers else key
        except ValueError:
            root = key
        writer = writers.get(str(root))
        if writer is None:
            add(f"citation {key}", False, f"cites '{key}', which no step wrote")
            continue
        value = blackboard.get(key)
        cited_values.append(value)
        is_input = writer["source"] == _SOURCE_INPUT
        if not is_input:
            if writer["entry"] is None:
                add(f"citation {key}", False, f"cites '{key}', whose step has no trace entry")
                continue
            tool_cited += 1
        add(f"citation {key}", True, seen="input" if is_input else writer["source"])

        if quote is None or quote == "":
            add(f"quote {key}", False, f"the citation of '{key}' has no quote")
        else:
            cited_quotes.append(quote)
            add(f"quote {key}", quote_in(quote, value),
                f"quote {preview(quote, 80)!r} does not appear in '{key}'", seen=preview(value, 120))

        entry = writer["entry"]
        if entry is not None and entry.get("status") != "success":
            details = entry.get("details") or {}
            reason = details.get("error") or "the step failed"
            add(f"contract {key}", False,
                f"cites '{key}', whose step {entry['node']} failed: {reason}", seen=entry["status"])
        elif entry is not None:
            add(f"contract {key}", True)

    add("cited", tool_cited > 0, "no tool output is cited", seen=tool_cited)

    available = numbers_in(cited_quotes) + numbers_in(cited_values) + numbers_in(task or "")
    for i, comp in enumerate(report.computations):
        expr = comp.get("expr") if isinstance(comp, dict) else None
        name = f"compute {expr}" if expr else f"compute {i + 1}"
        if not expr:
            add(name, False, f"computation {i + 1} has no expr")
            continue
        try:
            value, operands = safe_eval(expr)
        except ValueError as exc:
            add(name, False, f"computation '{expr}' cannot be checked: {exc}")
            continue
        missing = [o for o in operands if not any(_same(abs(o), abs(n)) for n in available)
                   and not any(_same(abs(o), c) for c in CONSTANTS)]
        if missing:
            add(name, False, f"computation '{expr}' uses {', '.join(f'{m:g}' for m in missing)}, "
                "found in no cited output or the task")
            continue
        stated = comp.get("value")
        add(name, matches_stated(value, stated),
            f"computation '{expr}' gives {value:g}, not {stated!r}", seen=value)

"""
synthesizer.py — the prompt for one step's formula, and the formula in the answer.

The prompt has a fixed set of parts: the step, a few tool cards, a line for each
earlier step, and, after a failure, the last attempt and why it failed. Never
the conversation.
"""

from __future__ import annotations

import ast
import re
from typing import Collection, Dict, List, Tuple

SYSTEM = """\
You write ONE Simple Steps formula: the formula of the current step, and \
nothing else. No explanation, no JSON, no assignment. A person reviews it \
before it runs.

{syntax}
Answer with the formula alone, on one line, starting with =
"""

_FENCE = re.compile(r"```[\w-]*[ \t]*\n?(.*?)```", re.S)
_LABEL = re.compile(r"^(?:formula|expression|answer)\s*:\s*", re.I)
_ASSIGN = re.compile(r"^(?:[A-Za-z_]\w*|wf\[[^\]]+\])\s*=(?!=)\s*")


def system_prompt(syntax: str) -> str:
    return SYSTEM.format(syntax=syntax.strip() + "\n")


def step_messages(system: str, *, step: str, tools: str, earlier: str, notes: str = "",
                  attempt: str = "", error: str = "", start: str = "") -> List[Dict[str, str]]:
    """The two messages that ask for one step's formula. *start*: how it must
    begin, when that's known; said last, where a small model heeds it most."""
    parts = [f"Earlier steps:\n{earlier or '(none)'}"]
    if notes:
        parts.append(notes)
    parts += [f"Tools:\n{tools}", f"Step: {step}"]
    if error:
        tried = f"Your last formula: {attempt}\n" if attempt else ""
        parts.append(f"{tried}It can't be used: {error}\nWrite it again, corrected.")
    parts.append(f"Formula, starting with {start}" if start else "Formula:")
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(parts)}]


def _clean(text: str) -> str:
    text = _LABEL.sub("", text.strip().strip("`").strip())
    return _ASSIGN.sub("", text).lstrip("=").strip()


def _is_expression(text: str) -> bool:
    if "(" not in text and "[" not in text:      # "Sure" is an expression too
        return False
    try:
        ast.parse(text, mode="eval")
    except (SyntaxError, ValueError):
        return False
    return True


def extract_formula(text: str) -> str:
    """The formula in a model's answer, as ``=…``: in a code fence, after a
    label, assigned to the step's name or among prose; the last one, since a
    model that thinks aloud answers at the end. Without one, the first line, so
    the checker can say what's wrong with it. Empty for no answer."""
    text = (text or "").strip()
    first = ""
    for block in [*reversed(_FENCE.findall(text)), text]:
        for candidate in [block, *reversed(block.splitlines())]:
            formula = _clean(candidate)
            if _is_expression(formula):
                return "=" + (formula if "\n" not in formula else ast.unparse(ast.parse(formula, mode="eval")))
        lines = [c for c in map(_clean, block.splitlines()) if c]
        first = first or (lines[0] if lines else "")
    return f"={first}" if first else ""


def split_nested(name: str, formula: str, taken: Collection[str] = ()) -> List[Tuple[str, str]]:
    """*formula* as steps that each apply one operation: ``f(g(wf["a"]))`` is
    ``g(wf["a"])`` in a step of its own, then ``f`` of that step. The last one
    is *name*; new names avoid *taken*. Unchanged when nothing is nested."""
    try:
        tree = ast.parse(formula.lstrip("="), mode="eval")
    except (SyntaxError, ValueError):
        return [(name, formula)]
    used, steps = {name, *taken}, []

    def reads_a_step(node: ast.AST) -> bool:
        return any(isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == "wf"
                   for n in ast.walk(node))

    def lift(call: ast.Call) -> None:
        for i, arg in enumerate(call.args):
            if not (isinstance(arg, ast.Call) and reads_a_step(arg)):
                continue
            lift(arg)
            new, n = f"{name}_input", 2
            while new in used:
                new, n = f"{name}_input{n}", n + 1
            used.add(new)
            steps.append((new, "=" + ast.unparse(arg)))
            call.args[i] = ast.parse(f'wf["{new}"]', mode="eval").body

    if not isinstance(tree.body, ast.Call):
        return [(name, formula)]
    lift(tree.body)
    return [*steps, (name, "=" + ast.unparse(tree))] if steps else [(name, formula)]

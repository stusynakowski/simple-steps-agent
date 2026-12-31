"""
builder.py — a milestone's steps, built one at a time.

For each step: gather its few tools, ask the model for one formula, check it,
and send the reason back while tries are left. A step that passes is settled,
and the next one can read it. A step the model can't get right, or answers
the same way twice, goes once to *helper*. A step nobody gets right ends the build:
the steps after it usually read it, and the ones before it still stand.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Collection, Dict, List, Optional, Sequence

from .synthesizer import extract_formula, split_nested, step_messages, system_prompt


@dataclass(frozen=True)
class StepSpec:
    """A planned step. *formula* and *error*: what's there now and why it
    failed, when the step is being fixed. *start*: how its formula must begin."""
    name: str
    purpose: str
    formula: str = ""
    error: str = ""
    start: str = ""


@dataclass(frozen=True)
class BuiltStep:
    name: str
    formula: str
    #: Why the formula can't be used, when tries ran out; else None.
    problem: Optional[str]
    attempts: int
    prompt_chars: int


def build_steps(specs: Sequence[StepSpec], *,
                ask: Callable[[List[Dict[str, str]]], str],
                tools: Callable[[StepSpec], str],
                earlier: Callable[[StepSpec, List[BuiltStep]], str],
                check: Callable[[StepSpec, str, List[BuiltStep]], Optional[str]],
                syntax: str, notes: str = "", retries: int = 2,
                helper: Optional[Callable[[List[Dict[str, str]]], str]] = None,
                taken: Collection[str] = (),
                mend: Optional[Callable[[StepSpec, str, List[BuiltStep]], str]] = None) -> List[BuiltStep]:
    """Build *specs* in order.

    *ask* sends messages and returns text; *tools* gives a step's tool cards;
    *earlier* describes the steps it may read; *check* says why a formula can't
    be used, or None. The last two are given what this call has built so far.
    *helper* asks another model, usually a larger one, when *ask*'s is stuck.
    An operation nested in a formula becomes a step before it, named so that
    it's none of *taken* or *specs*. *mend* may correct a formula mechanically
    before it's checked; it returns the formula to use.
    """
    system = system_prompt(syntax)
    built: List[BuiltStep] = []
    for spec in specs:
        cards, table = tools(spec), earlier(spec, built)
        formula, problem = spec.formula, spec.error
        chars = attempt = 0
        while True:
            attempt += 1
            stuck = attempt > retries + 1
            messages = step_messages(system, step=f"{spec.name}: {spec.purpose}", tools=cards,
                                     earlier=table, notes=notes, attempt=formula, error=problem,
                                     start="" if stuck else spec.start)
            chars = max(chars, sum(len(m["content"]) for m in messages))
            answer = extract_formula((helper if stuck and helper else ask)(messages))
            repeated, formula = answer == formula, answer
            extra: List[BuiltStep] = []
            names = {*taken, *(s.name for s in specs), *(b.name for b in built)}
            for name, part in split_nested(spec.name, mend(spec, answer, built) if mend else answer, names):
                one = spec if name == spec.name else replace(spec, name=name, formula="", error="")
                problem = check(one, part, built + extra) or ""
                if problem:
                    break
                extra.append(BuiltStep(name, part, None, attempt, chars))
            if not problem:
                built += extra
                break
            if stuck or (attempt > retries and helper is None):
                break
            if repeated:                 # it would only say it again
                if helper is None:
                    break
                attempt = max(attempt, retries + 1)
        if problem:
            built.append(BuiltStep(spec.name, formula, problem, attempt, chars))
            break
    return built

"""
examples.py — finished workflows, found again by a similar goal.

Only the planner reads them: "a goal like this was met by these steps". Each is
a goal and its steps as ``name = formula`` lines, one JSON object per line of a
file.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Union

from .retrieval import Embed, rank


@dataclass(frozen=True)
class Example:
    goal: str
    chain: str


class ExampleStore:
    """The examples in the file at *path*. A line that can't be read is skipped."""

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)

    def all(self) -> List[Example]:
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                data = json.loads(line)
                out.append(Example(str(data["goal"]), str(data["chain"])))
            except (ValueError, KeyError, TypeError):
                continue
        return out

    def add(self, goal: str, chain: str) -> bool:
        """Keep an example; False when it's empty or already there."""
        example = Example(goal.strip(), chain.strip())
        if not example.goal or not example.chain or example in self.all():
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(example)) + "\n")
        return True

    def closest(self, goal: str, k: int = 2, embed: Optional[Embed] = None) -> List[Example]:
        examples = self.all()
        keys = rank(goal, {str(i): e.goal for i, e in enumerate(examples)}, k, embed)
        return [examples[int(i)] for i in keys]


def render(examples: Sequence[Example], budget: int = 3000) -> str:
    """The examples as the planner reads them: whole ones only, within *budget*
    characters. Empty when there are none."""
    blocks, used = [], 0
    for e in examples:
        block = f"# goal: {e.goal}\n{e.chain}"
        if used + len(block) > budget:
            continue
        blocks.append(block)
        used += len(block)
    if not blocks:
        return ""
    return ("EXAMPLES (finished workflows with similar goals; adapt their structure):\n"
            + "\n\n".join(blocks))

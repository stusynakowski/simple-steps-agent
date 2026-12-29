"""
The Simple Steps copilot's builder, on the design of Pithy Agents: one checked
formula at a time, each from a small prompt.

Nothing here imports the platform, calls a model or runs a tool. The platform
passes in what differs: how to ask the model, the tool cards, and the checker.
"""

from .builder import BuiltStep, StepSpec, build_steps
from .examples import Example, ExampleStore, render
from .retrieval import rank
from .synthesizer import extract_formula, split_nested, step_messages, system_prompt

__all__ = ["BuiltStep", "StepSpec", "build_steps", "Example", "ExampleStore", "render",
           "rank", "extract_formula", "split_nested", "step_messages", "system_prompt"]

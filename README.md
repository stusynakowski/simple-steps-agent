# Simple Steps Agent

The builder behind the [Simple Steps](https://github.com/stusynakowski/Simple_Steps)
copilot. Given a planned step, it asks a model for **one formula**, has it
checked, and sends the reason back if it's refused. It never runs anything:
the user reads, applies and runs each step.

The design comes from [Pithy Agents](https://github.com/stusynakowski/Pithy_Agents).
What the copilot is and does is in
[docs/simple-steps-agend_context_plan.md](docs/simple-steps-agend_context_plan.md).

## How a milestone is built

For each step of the milestone, in order:

1. **Retrieve** the tool the plan chose, or the few closest when it chose none.
2. **Ask** for one formula. The prompt holds the syntax, the step, those tools,
   a line for each earlier step, and the user's goal and notes. Never the
   conversation.
3. **Check** it with the platform's checker, which knows the real columns. No
   model call, and nothing runs.
4. **Repair**: a refused formula goes back with the reason, up to
   `Agent.retries` times. If the model repeats itself or runs out of tries, the
   planner is asked once. If that fails too, the build stops there, and the
   steps already built stand.

## What came from Pithy

| Pithy | Here |
|---|---|
| One expression at a time (`synthesizer.py`, the loop in `agent.py`) | `synthesizer.py`, `builder.py` |
| Tool retrieval (`retrieval.py`) | `retrieval.py`; names are split into words, so `line_total` matches "line total" |
| Chain store (`chainstore.py`) | `examples.py`: finished workflows, shown to the planner |
| Planner and execution models | `Agent(planner=...)` in the platform |
| Variable table | the earlier steps, with columns, size and sample rows |
| Validator | the platform's own checker, which knows the formula syntax, plus a check that the tool is one the app enabled |
| Planner | the platform's, which also asks questions and sets milestones |
| Executor, `auto_run`, approval callback | left out: the copilot doesn't run steps |

## Use it

Install it beside Simple Steps, and the copilot uses it:

```bash
pip install -e ../simple-steps-agent     # in Simple Steps' environment
```

Without it, the copilot asks for a whole milestone at once, as before.

```python
from SIMPLE_STEPS import App
from SIMPLE_STEPS.agent.model import Agent

app = App(tools=[...], agent=Agent(
    model="qwen2.5-coder:3b",                    # writes the formulas
    planner="qwen2.5:14b-instruct",              # plans; default: the same model
    top_tools=4,                                 # tools shown when the plan names none
    embed_model="nomic-embed-text",              # find tools by meaning; default: by words
    remember=True,                               # keep finished workflows as examples
    # stepwise=False,                            # whole milestones, as before
))
```

A `planner` name is a model on the same server; pass an `Agent(...)` for one
elsewhere. Without an `agent=` in the app, `"model"` and `"planner"` can be set
in `~/.simple_steps/agent.json`. The settings panel doesn't show the planner
yet, but keeps it when it saves.

Prefer an instruct model for the formulas. A reasoning model can spend its
whole answer thinking aloud; `qwen3:4b` does.

## Develop

The package uses only the standard library and doesn't import the platform,
which passes in the model, the tool cards and the checker
(`src/SIMPLE_STEPS/agent/stepwise.py` there).

```bash
python -m pytest     # tests/test_platform.py needs Simple Steps installed
```

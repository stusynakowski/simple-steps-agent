"""The builder inside Simple Steps (spec 018, REQ-COPILOT-060 on), with scripted
models. Skipped where the platform isn't installed."""

import json
import re

import pytest

pytest.importorskip("SIMPLE_STEPS")

from SIMPLE_STEPS import simple_step_tool  # noqa: E402
from SIMPLE_STEPS.agent import config, copilot, model, scope, sessions, stepwise  # noqa: E402
from SIMPLE_STEPS.agent.model import Agent, ModelError  # noqa: E402

if not hasattr(Agent, "stepwise") or stepwise.method is None:
    pytest.skip("this Simple Steps has no stepwise builder", allow_module_level=True)


@simple_step_tool
def shop_orders() -> list:
    """The shop's orders."""
    return []


@simple_step_tool
def order_value(price: float, quantity: int) -> float:
    """What an order is worth: price times quantity."""
    return price * quantity


def _unrelated(i):
    def tool(x: int) -> int:
        return x
    tool.__name__ = tool.__qualname__ = f"unrelated_{i}"
    tool.__doc__ = f"Tune radio {i}."
    return simple_step_tool(tool)


for _i in range(20):
    _unrelated(_i)

PLAN = {"resources": [], "steps": [
    {"name": "orders", "tool": "shop_orders", "purpose": "the orders"},
    {"name": "values", "tool": "order_value", "purpose": "what each order is worth"}],
    "milestones": [{"title": "Value the orders", "steps": ["orders", "values"], "check": "a value each"}]}
GOOD = {"orders": "=shop_orders[mod.source()]()", "values": '=order_value[mod.map()](wf["orders"])'}


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLE_STEPS_AGENT_SESSIONS", str(tmp_path))


def scripted(answers, prompts):
    def generate(messages):
        prompts.append(messages)
        step = re.search(r"^Step: (\w+)", messages[-1]["content"], re.M)
        return answers[step[1]].pop(0) if step else json.dumps({"summary": "A plan.", "plan": PLAN})
    return generate


def building(agent):
    session = sessions.new_session("w")
    copilot.turn(agent, session, message="Value every order")
    copilot.turn(agent, session, action="accept")
    assert session["phase"] == "build"
    return session


def changes(session):
    return {c["name"]: c for c in session["messages"][-1]["proposal"]["changes"]}


def test_a_milestone_is_built_one_formula_at_a_time():
    prompts = []
    agent = Agent(generate=scripted({"orders": [GOOD["orders"]], "values": ["=nope[mod.map()](1)", GOOD["values"]]}, prompts))
    session = building(agent)
    copilot.turn(agent, session)
    assert {n: (c["kind"], c["formula"], c["problem"]) for n, c in changes(session).items()} == {
        n: ("add", f, None) for n, f in GOOD.items()}
    assert session["trace"][-1]["model_calls"] == 3
    values = prompts[-2][-1]["content"]
    assert 'wf["orders"]: not run yet' in values and "price times quantity" in values
    assert 'Use as: =order_value[mod.map()' in values
    assert "Tune radio" not in values      # the plan chose the tool
    assert "Value every order" in values and all(len(p) == 2 for p in prompts[-3:])


@pytest.mark.parametrize("formula, says", [
    ('=load_csv[mod.source()](path="/etc/passwd")', "isn't one of this app's tools"),
    ('=order_value[mod.map()](wf["values"])', "isn't an earlier step"),
    ('=wf["nope"]', "isn't an earlier step"),
    ('=order_value[mod.map()]((lambda: 1)())', "lambda"),
    ('=__import__("os").system("x")', "must use the syntax"),
    ("I can't help with that", "must use the syntax"),
    ("", "empty"),
])
def test_what_the_checks_refuse(formula, says):
    agent = Agent(retries=0, generate=scripted({"orders": [GOOD["orders"]], "values": [formula]}, []))
    session = building(agent)
    copilot.turn(agent, session)
    assert changes(session)["orders"]["problem"] is None
    assert says in changes(session)["values"]["problem"]


@pytest.mark.parametrize("formula", [
    '=zip_(wf["orders"], wf["orders"])', '=stack(wf["orders"], wf["orders"])',
    '=join(wf["orders"], wf["orders"], on="price")', '=identity[mod.slice(stop=2)](wf["orders"])',
    '=count[mod.collapse()](wf["orders"])',
])
def test_what_is_built_in_is_accepted(formula, monkeypatch):
    planned = re.split(r"[(\[]", formula[1:])[0]
    monkeypatch.setitem(PLAN["steps"][1], "tool", planned)
    agent = Agent(retries=0, generate=scripted({"orders": [GOOD["orders"]], "values": [formula]}, []))
    session = building(agent)
    copilot.turn(agent, session)
    assert changes(session)["values"]["problem"] is None


def test_a_failed_step_is_rewritten_with_its_error_and_the_users_words():
    prompts = []
    agent = Agent(generate=scripted({"values": [GOOD["values"]]}, prompts))
    session = building(agent)
    session["messages"].append({"role": "user", "content": "round to cents"})
    steps = [{"name": "orders", "formula": GOOD["orders"], "status": "completed"},
             {"name": "values", "formula": "=order_value[mod.map()](1)", "status": "error", "error": "no price column"}]
    copilot.turn(agent, session, steps=steps)
    sent = prompts[-1][-1]["content"]
    assert "no price column" in sent and "round to cents" in sent
    assert changes(session)["values"]["kind"] == "change" and "orders" not in changes(session)


def test_the_planner_plans_and_the_builder_builds():
    planned, built = [], []
    agent = Agent(model="small", generate=scripted({"orders": [GOOD["orders"]], "values": [GOOD["values"]]}, built),
                  planner=Agent(model="large", generate=scripted({}, planned)))
    session = building(agent)
    copilot.turn(agent, session)
    assert (len(planned), len(built)) == (1, 2)
    assert [t["model"] for t in session["trace"]] == ["large", "small", "small"]


@pytest.mark.parametrize("keep", [True, False])
def test_a_finished_workflow_is_an_example_only_when_asked(keep, monkeypatch):
    prompts = []
    agent = Agent(remember=keep, generate=scripted({}, prompts))
    session = building(agent)
    monkeypatch.setattr(copilot, "_validate", lambda *a: (True, "Good."))
    steps = [{"name": n, "formula": f, "status": "completed"} for n, f in GOOD.items()]
    copilot.turn(agent, session, steps=steps)
    assert session["phase"] == "done"
    building(agent)
    assert ('values = order_value[mod.map()](wf["orders"])' in str(prompts[-1][1]["content"])) is keep
    assert len(sessions.list_sessions()) == 0


def test_stepwise_off_asks_for_the_whole_milestone():
    asked = []

    def generate(messages):
        asked.append(messages)
        if messages[0]["content"] == copilot.PLAN_PROMPT:
            return json.dumps({"summary": "", "plan": PLAN})
        return json.dumps({"summary": "", "steps": [{"name": n, "formula": f} for n, f in GOOD.items()]})

    agent = Agent(stepwise=False, generate=generate)
    session = building(agent)
    copilot.turn(agent, session)
    assert len(changes(session)) == 2 and session["trace"][-1]["model_calls"] == 1
    assert asked[-1][1]["content"].count("Tune radio") == 20


def test_a_free_request_names_the_tools_it_does_not_describe():
    shown = stepwise.closest_tools(Agent(generate=str), "what is each order worth?")
    text = scope.catalog_text(shown)
    assert len(shown) == stepwise.PROPOSE_TOOLS and "order_value(price" in text
    assert "less likely to fit" in text and all(t in text for t in scope.tool_ids())


def test_reasoning_is_dropped_and_a_formula_is_not_asked_for_as_json(monkeypatch):
    bodies = []
    reply = {"choices": [{"message": {"content": "<think>{maybe}</think>\n=f(1)"}}]}
    monkeypatch.setattr(model, "_request", lambda a, url, body, timeout: bodies.append(body) or reply)
    agent = Agent(model="m")
    assert model.complete(agent, [], json_mode=False) == "=f(1)"
    model.complete(agent, [])
    assert ["response_format" in b for b in bodies] == [False, True]


def test_embeddings_are_asked_for_once_per_text(monkeypatch):
    asked = []

    def request(agent, url, body, timeout):
        asked.append(body["input"])
        return {"data": [{"index": i, "embedding": [len(t), 1]} for i, t in enumerate(body["input"])]}

    monkeypatch.setattr(model, "_request", request)
    embed = model.embedder(Agent(model="m", embed_model="e"))
    assert embed(["a", "bb"]) == [[1, 1], [2, 1]] and embed(["bb", "ccc"]) == [[2, 1], [3, 1]]
    assert asked == [["a", "bb"], ["ccc"]]
    assert model.embedder(Agent(model="m")) is None
    monkeypatch.setattr(model, "_request", lambda *a: {"data": []})
    with pytest.raises(ModelError):
        embed(["new"])


def test_the_connection_test_covers_the_planner():
    def broken(messages):
        raise RuntimeError("down")

    works = Agent(generate=lambda m: '{"ok": true}')
    assert model.test_connection(works)["ok"]
    works.planner = Agent(generate=broken)
    result = model.test_connection(works)
    assert not result["ok"] and result["detail"].startswith("the planner:")


def test_the_default_models_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "small")
    monkeypatch.setenv("OLLAMA_PLANNER", "large")
    assert (Agent().model, Agent().planner.model) == ("small", "large")
    assert Agent(model="mine").planner is None


def test_a_planner_name_is_a_model_on_the_same_server_and_is_saved(tmp_path, monkeypatch):
    monkeypatch.setenv("SIMPLE_STEPS_AGENT_FILE", str(tmp_path / "agent.json"))
    config.save_settings({"model": "small", "planner": "large", "base_url": "http://here/v1", "api_key": "k"})
    config.save_settings({"model": "small2"})               # the panel's save leaves the planner alone
    agent = config.saved_agent()
    assert (agent.model, agent.planner.model) == ("small2", "large")
    assert (agent.planner.base_url, agent.planner.key(), agent.planner.planner) == ("http://here/v1", "k", None)
    assert config.public_settings()["planner"] == "large"
    assert config.save_settings({"planner": ""})["planner"] == ""


def test_only_the_planner_may_change_the_planned_tool():
    other = '=identity[mod.slice(stop=2)](wf["orders"])'
    def agent(planner):
        return Agent(retries=0, planner=planner, generate=scripted(
            {"orders": [GOOD["orders"]], "values": [other]}, []))
    session = building(agent(None))
    copilot.turn(agent(None), session)
    assert "the plan says to use order_value" in changes(session)["values"]["problem"]
    copilot.turn(agent(Agent(generate=lambda m: other)), session)
    assert changes(session)["values"]["problem"] is None


def test_cores_own_check_knows_the_columns_but_not_paired_rows():
    import pandas as pd
    data = {"o": pd.DataFrame({"price": [1.0], "quantity": [2]}), "v": pd.DataFrame({"value": [2.0]})}
    problem = lambda formula: stepwise._core_problem(formula, data.get)  # noqa: E731
    assert problem('=order_value[mod.map(), mod.name("value")](wf["o"])') is None
    assert problem('=zip_(wf["o"], wf["v"])') is None            # valid where the rows match; core says at run
    assert "price" in problem('=order_value[mod.map()](wf["v"])')
    assert "nope" in problem('=identity[mod.sort(by="nope")](wf["o"])')
    assert "retired" in problem('=order_value[mod.map(name="value")](wf["o"])')
    assert "price" in problem('=join(wf["o"], wf["v"], on="price")')
    assert problem('=order_value[mod.map()](wf["gone"])') is None


def test_the_taught_syntax_is_what_core_accepts():
    """Every form in the prompt, on real columns: a retired one fails here."""
    import pandas as pd
    from SIMPLE_STEPS.agent.proposals import SYNTAX
    table = pd.DataFrame({"col": [{"a": 1}], "old": [2], "price": [1.0], "quantity": [2]})
    forms = [m[1] for m in re.finditer(r"^  (=(?:tool|identity)\[.*?\]\((?:wf\[\"a\"\]|n=3)\))", SYNTAX, re.M)]
    assert len(forms) >= 10
    for form in forms:
        if "mod.source" in form:
            continue
        formula = form.replace("=tool[", "=count[" if "collapse" in form else "=order_value[")
        assert stepwise._core_problem(formula, lambda name: table) is None, formula

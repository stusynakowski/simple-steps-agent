"""The builder on its own: no platform, no model."""

import pytest

from simple_steps_agent import (ExampleStore, StepSpec, build_steps, extract_formula, rank,
                                render, split_nested)

CARDS = {"line_total": "line_total(price, quantity) An order's total",
         "month_of": "month_of(date) The month an order was placed",
         "send_mail": "send_mail(to) Send a message"}


def test_rank_matches_words_inside_names():
    assert rank("the line totals", CARDS, 1) == ["line_total"]
    assert rank("anything", CARDS, 3) == list(CARDS)


def test_rank_uses_embeddings_and_falls_back_to_words():
    calls = []

    def embed(texts):
        calls.append(texts)
        return [[1, 0], [0, 1], [0, 1], [1, 0]]

    def broken(texts):
        raise RuntimeError("no embeddings here")

    assert rank("line total", CARDS, 1, embed) == ["send_mail"] and calls
    assert rank("line total", CARDS, 1, broken) == ["line_total"]


F = '=line_total[mod.map(name="total")](wf["orders"])'


@pytest.mark.parametrize("answer", [
    F, F[1:], f"```python\n{F}\n```", f"`{F}`", f"Formula: {F}", f"totals {F}", f"totals = {F[1:]}",
    f'First I read\nwf["orders"]\nand maybe\n=guess(1)\nso:\n{F}', f"```\n=guess(1)\n```\nNo:\n```\n{F}\n```",
    f'wf["totals"] {F}', f"Sure! Here is the formula:\n\n{F}\n\nIt multiplies them.",
])
def test_extract_formula(answer):
    assert extract_formula(answer) == F


def test_extract_formula_spread_over_lines_and_hopeless():
    assert extract_formula('```\n=join(\n  wf["a"],\n  wf["b"],\n)\n```') == "=join(wf['a'], wf['b'])"
    assert extract_formula("") == ""
    assert extract_formula("I can't do that") == "=I can't do that"


def build(answers, specs, check, retries=2):
    prompts = []

    def ask(messages):
        prompts.append(messages[-1]["content"])
        return answers.pop(0)

    built = build_steps(specs, ask=ask, tools=lambda s: "cards",
                        earlier=lambda s, done: ", ".join(b.name for b in done),
                        check=check, syntax="SYNTAX", retries=retries)
    return built, prompts


def test_a_refused_formula_goes_back_with_the_reason_only():
    built, prompts = build(["=bad(1)", "=good(1)", "=good(2)"], [StepSpec("a", "x"), StepSpec("b", "y")],
                           lambda s, f, done: "no tool named bad" if "bad" in f else None)
    assert [(b.formula, b.problem, b.attempts) for b in built] == [("=good(1)", None, 2), ("=good(2)", None, 1)]
    assert "=bad(1)" in prompts[1] and "no tool named bad" in prompts[1]
    assert "bad" not in prompts[2] and "Earlier steps:\na" in prompts[2]


def test_a_step_out_of_tries_ends_the_build():
    built, prompts = build(["=ok(1)", "=bad(1)", "=bad(2)"],
                           [StepSpec("a", ""), StepSpec("b", ""), StepSpec("c", "")],
                           lambda s, f, done: "refused" if "bad" in f else None, retries=1)
    assert [(b.name, b.problem) for b in built] == [("a", None), ("b", "refused")]
    assert len(prompts) == 3


def test_a_failed_step_starts_from_its_formula_and_error():
    _, prompts = build(["=ok(1)"], [StepSpec("a", "", "=old(1)", "KeyError: price")], lambda *a: None)
    assert "=old(1)" in prompts[0] and "KeyError: price" in prompts[0]


def test_examples_are_kept_once_and_found_by_goal(tmp_path):
    store = ExampleStore(tmp_path / "deep" / "examples.jsonl")
    assert store.closest("anything") == [] and render([]) == ""
    assert store.add("revenue per city", "a = load()")
    assert not store.add("revenue per city", "a = load()")
    assert not store.add("", "a = load()")
    store.add("caption the photos", "b = caption()")
    with store.path.open("a") as f:
        f.write("not json\n")
    assert [e.goal for e in store.closest("city revenue, highest first", k=1)] == ["revenue per city"]
    assert len(render(store.all(), budget=60)) < 160 and "caption" not in render(store.all(), budget=40)


def test_a_stuck_model_hands_the_step_to_the_helper_once():
    def run(answers, help_answers, retries=2):
        return build_steps([StepSpec("a", "")], ask=lambda m: answers.pop(0), helper=lambda m: help_answers.pop(0),
                           tools=lambda s: "", earlier=lambda s, b: "", syntax="", retries=retries,
                           check=lambda s, f, b: "refused" if "bad" in f else None)[0]

    repeats, help_answers = ["=bad(1)", "=bad(1)", "=never(1)"], ["=ok(1)"]
    assert run(repeats, help_answers, retries=5).formula == "=ok(1)" and repeats == ["=never(1)"]
    assert run(["=bad(1)", "=bad(2)"], ["=ok(1)"], retries=1).problem is None
    assert run(["=bad(1)", "=bad(2)"], ["=bad(3)"], retries=1).problem == "refused"


def test_a_repeated_answer_without_a_helper_ends_the_tries():
    built, prompts = build(["=bad(1)", "=bad(1)", "=never(1)"], [StepSpec("a", "")], lambda *a: "refused")
    assert len(prompts) == 2 and built[0].problem == "refused"


def test_a_nested_operation_becomes_its_own_step():
    nested = '=total[mod.collapse(by="c")](zip_(wf["a"], line[mod.map()](wf["a"])), k=[1])'
    assert split_nested("t", nested, {"t_input"}) == [
        ("t_input2", "=line[mod.map()](wf['a'])"),
        ("t_input3", "=zip_(wf['a'], wf['t_input2'])"),
        ("t", "=total[mod.collapse(by='c')](wf['t_input3'], k=[1])")]
    for alone in (F, "=not python (", '=f[mod.map()](g(1))', '=wf["a"]'):
        assert split_nested("t", alone) == [("t", alone)]


def test_a_split_formula_is_built_whole_or_not_at_all():
    answers = ['=f(bad(wf["a"]))', '=f(ok(wf["a"]))']
    built, prompts = build(answers, [StepSpec("t", "")], lambda s, f, done: "no bad" if "=bad" in f else None)
    assert [(b.name, b.formula) for b in built] == [("t_input", "=ok(wf['a'])"), ("t", "=f(wf['t_input'])")]
    assert len(prompts) == 2 and "=f(bad(" in prompts[1]

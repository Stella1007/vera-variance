import json

import pytest

import vera


def test_analysis_fields(engine, public_works):
    a = engine.analyze(public_works)
    assert a.variance == pytest.approx(a.actual - a.budget)
    assert a.direction == "unfavorable"
    assert [d.tag for d in a.drivers] == [f"E{i}" for i in range(1, len(a.drivers) + 1)]
    assert all(e.supports in {d.tag for d in a.drivers} for e in a.evidence)
    assert a.card.startswith("Scope: Public Works, 2024.") and "[E0]" in a.card and "[T1]" in a.card
    assert len(a.drivers_frame()) == len(a.drivers) and len(a.evidence_frame()) == len(a.evidence)


def test_serialisation(engine, public_works):
    ex = engine.explain(public_works)
    d = json.loads(ex.to_json())
    assert d["analysis"]["totals"]["direction"] == "unfavorable"
    assert d["backend"] == "template"
    md = ex.to_markdown()
    assert "| E1 |" in md and "Keystone Paving" in md
    assert "[" not in ex.plain_text


def test_template_explanation_uses_card_numbers(engine, north):
    ex = engine.explain(north)
    a = ex.analysis
    assert f"EUR {abs(a.variance):,.0f}" in ex.text
    assert ex.raw == ex.text and ex.backend == "template"


def test_llm_receives_card_and_question(public_works):
    seen = {}

    def fake(messages, max_tokens):
        seen["messages"] = messages
        return "Keystone Paving contributed $114,001 [E1][T1]."

    ex = vera.VERA(llm=vera.CallableLLM(fake)).explain(public_works, question="Why is Public Works over budget?")
    user = seen["messages"][1]["content"]
    assert "Evidence card" in user and "Question: Why is Public Works over budget?" in user
    assert ex.question == "Why is Public Works over budget?"
    assert "$114,001" in ex.text


def test_ask_without_llm_routes_by_keywords(engine, libraries):
    ans = engine.ask(libraries, "Was any invoice paid twice?")
    assert ans.intent == "duplicates" and "Metro Office Supply" in ans.text
    assert engine.ask(libraries, "What should I review first?").intent == "priority"
    with pytest.raises(ValueError):
        engine.ask(libraries, "Anything?", mode="free")


def test_ask_with_llm_intent(libraries):
    eng = vera.VERA(llm=vera.ScriptedLLM(["duplicates"]))
    ans = eng.ask(libraries, "Could something have been booked more than once?")
    assert ans.intent == "duplicates" and ans.mode == "intent"


def test_ask_free_form_is_verified(libraries):
    eng = vera.VERA(llm=vera.ScriptedLLM(["Metro Office Supply was paid $99,999 twice [E2][T1]."]))
    ans = eng.ask(libraries, "Was anything paid twice?", mode="free")
    assert "99,999" not in ans.text


def test_reuse_analysis(engine, public_works):
    a = engine.analyze(public_works)
    assert engine.explain(a).analysis is a
    assert engine.ask(a, "Which vendors caused the overspend?").intent == "contributors"


def test_parameters_change_the_card(public_works):
    a = vera.VERA(k=3, max_drivers=2).analyze(public_works)
    assert len(a.drivers) <= 2 and len(a.evidence) <= 3

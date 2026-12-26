"""The verifier keeps supported claims, repairs wrong numbers, entities and directions, and removes the rest."""
import pytest

import vera
from conftest import numbers


def allowed_numbers(analysis):
    vals = {analysis.budget, analysis.actual, analysis.variance, abs(analysis.variance), analysis.variance_pct,
            abs(analysis.variance_pct)}
    for d in analysis.drivers:
        vals |= {d.variance, abs(d.variance), 100 * d.share, abs(100 * d.share)}
        vals |= {x for x in (d.budget, d.actual, d.rate_component, d.volume_component) if x is not None}
        vals |= {abs(x) for x in (d.rate_component, d.volume_component) if x is not None}
        vals |= {100 * f["share"] for f in d.control_findings}
    for e in analysis.evidence:
        vals |= {e.amount, abs(e.amount)}
    return vals


def supported(x, vals):
    return any(abs(x - v) <= max(0.51, 0.005 * abs(v)) for v in vals)


def explain_with(answer, scope, **kw):
    llm = vera.ScriptedLLM([answer])
    return vera.VERA(llm=llm, **kw).explain(scope), llm


def test_correct_explanation_is_kept(public_works):
    a = vera.VERA().analyze(public_works)
    text = (f"Spending was ${a.actual:,.0f} against a budget of ${a.budget:,.0f} [E0]. "
            f"Keystone Paving contributed ${a.drivers[0].variance:,.0f} [E1][T1].")
    ex, _ = explain_with(text, public_works)
    assert f"${a.drivers[0].variance:,.0f}" in ex.text
    assert "Keystone Paving" in ex.text


def test_wrong_number_is_repaired(public_works):
    ex, _ = explain_with("Keystone Paving contributed $150,000 to the overspend [E1][T1].", public_works)
    assert "$150,000" not in ex.text
    assert "$114,001" in ex.text or "$118,500" in ex.text        # the driver's contribution or the cited posting
    assert ex.verification["repairs"] >= 1


def test_wrong_direction_is_repaired(public_works):
    ex, _ = explain_with("The total variance of $112,187 is favorable [E0].", public_works)
    assert "unfavorable" in ex.text


def test_fabricated_claim_is_removed(public_works):
    ex, _ = explain_with("Total spending was $699,487 [E0]. Fuel costs rose by $77,777 at Acme Petroleum.", public_works)
    assert "77,777" not in ex.text and "Acme" not in ex.text


@pytest.mark.parametrize("answer", [
    "The variance is $1 and Keystone Paving received $2 while Riverside Fleet Services got $3 [E1].",
    "Spending exceeded budget by 99.9% [E0]. Northside Power Co was 12% cheaper [E3].",
    "Everything is fine.",
])
def test_every_number_in_the_output_is_supported(public_works, answer):
    a = vera.VERA().analyze(public_works)
    ex, _ = explain_with(answer, public_works)
    vals = allowed_numbers(a)
    for x in numbers(ex.text):
        assert supported(x, vals), (x, ex.text)


def test_unverified_mode_keeps_raw_text(public_works):
    ex, _ = explain_with("Keystone Paving contributed $150,000 [E1].", public_works, verify=False)
    assert "$150,000" in ex.text and ex.verification == {}

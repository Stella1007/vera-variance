import json

from vera.cli import TEMPLATES, main
from vera.demo import _path


def _files(tmp_path, kind="expense"):
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps(TEMPLATES[kind]))
    if kind == "expense":
        return str(_path("demo_expense_postings.csv")), str(schema), str(_path("demo_expense_budget.csv"))
    return str(_path("demo_revenue_lines.csv")), str(schema), None


def test_demo_and_schema(capsys):
    assert main(["demo", "--format", "text"]) == 0
    assert "Keystone Paving" in capsys.readouterr().out
    assert main(["schema", "--kind", "revenue"]) == 0
    assert json.loads(capsys.readouterr().out)["ledger"]["kind"] == "revenue"


def test_scopes(tmp_path, capsys):
    post, schema, bud = _files(tmp_path)
    assert main(["scopes", post, "--schema", schema, "--budget", bud, "--format", "json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {r["unit"] for r in rows} == {"Libraries", "Parks", "Public Works"}
    pw = next(r for r in rows if r["unit"] == "Public Works")
    assert pw["top_type"] == "ONE_OFF" and pw["direction"] == "unfavorable"


def test_analyze_explain_ask(tmp_path, capsys):
    post, schema, bud = _files(tmp_path)
    base = [post, "--schema", schema, "--budget", bud, "--unit", "Libraries", "--period", "2024"]
    assert main(["analyze", *base, "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["drivers"][0]["type"] == "UNDERSPEND"
    out = tmp_path / "report.md"
    assert main(["explain", *base, "--out", str(out)]) == 0
    assert "Archive Consulting" in out.read_text()
    assert main(["ask", *base, "Were any invoices paid twice?"]) == 0
    assert "Metro Office Supply" in capsys.readouterr().out


def test_revenue_without_budget(tmp_path, capsys):
    post, schema, _ = _files(tmp_path, "revenue")
    assert main(["analyze", post, "--schema", schema, "--unit", "South", "--period", "2024-06", "--format", "card"]) == 0
    assert "Harbor Foods" in capsys.readouterr().out

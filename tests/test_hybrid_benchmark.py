from bench.hybrid_compare import compare


def test_fixture_ablation_uses_actual_legacy_graph_and_reports_simulated_units(tmp_path):
    result=compare(tmp_path/"comparison",runs=1)
    rows={r["strategy"]:r for r in result["rows"]}
    assert {k:v["llm_calls"] for k,v in rows.items()}=={"legacy":3,"fixed":6,"hybrid":2}
    assert all(r["fixture_finding_present"] for r in rows.values())
    assert result["usage_kind"]=="simulated fixture units"
    assert result["currency_cost"] is None and "NOT_ESTABLISHED" in result["release_gate"]

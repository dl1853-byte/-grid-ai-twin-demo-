from src.dispatch import optimize_dispatch, summarize_dispatch
from src.simulator import generate_fault_events, generate_timeseries


def test_dispatch_runs():
    df = generate_timeseries("高温局部峰值", seed=42)
    out = optimize_dispatch(df)
    summary = summarize_dispatch(out)
    assert len(out) == 24
    assert summary["unserved_mwh"] < 1e-6
    assert summary["total_load_mwh"] > 0


def test_fault_events():
    faults = generate_fault_events("暴雨山火高风险", seed=1)
    assert not faults.empty
    assert "risk_score" in faults.columns

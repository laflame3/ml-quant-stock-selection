import json

from ml_quant.config import ResearchConfig
from ml_quant.research import run_baseline


def test_baseline_writes_structured_results(tmp_path) -> None:
    metrics = run_baseline(
        ResearchConfig(periods=100, assets=4, top_n=1, horizon=3), tmp_path
    )
    assert metrics["data_kind"].startswith("deterministic synthetic")
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "portfolio_returns.csv").exists()
    saved = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert saved["selected_model"] in {"ridge", "random_forest"}
    assert "validation_mean_rank_ic" in saved
    assert (tmp_path / "daily_ic.csv").exists()
    assert (tmp_path / "test_predictions.csv").exists()

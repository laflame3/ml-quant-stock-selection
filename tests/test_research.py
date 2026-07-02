import json

import pandas as pd
import pytest

from ml_quant.config import CostConfig, ResearchConfig
from ml_quant.research import _benchmark_returns, run_baseline


def synthetic_config(**overrides: object) -> ResearchConfig:
    values: dict[str, object] = {
        "data_kind": "synthetic",
        "periods": 140,
        "assets": 6,
        "top_n": 2,
        "horizon": 3,
        "models": ("ridge", "random_forest"),
        "costs": CostConfig(),
    }
    values.update(overrides)
    return ResearchConfig(**values)


def test_baseline_writes_auditable_results(tmp_path) -> None:
    run_baseline(synthetic_config(), tmp_path)
    expected = {
        "metrics.json",
        "metadata.json",
        "portfolio_returns.csv",
        "benchmark_returns.csv",
        "holdings.csv",
        "daily_ic.csv",
        "quantile_returns.csv",
        "walk_forward.csv",
        "test_predictions.csv",
        "equity.svg",
    }
    assert expected.issubset({path.name for path in tmp_path.iterdir()})
    saved = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert saved["selected_model"] in {"ridge", "random_forest"}
    assert saved["execution_contract"].startswith("features at close t")
    assert saved["train_end"] < saved["validation_start"] < saved["test_start"]


def test_run_is_deterministic(tmp_path) -> None:
    left = run_baseline(synthetic_config(), tmp_path / "left")
    right = run_baseline(synthetic_config(), tmp_path / "right")
    assert left == right


def test_benchmark_pays_entry_and_exit_costs() -> None:
    scored = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-08", "2024-01-08"]),
            "forward_return": [0.01, 0.03, -0.01, 0.01],
        }
    )
    dates = set(pd.to_datetime(scored["date"]))
    result = _benchmark_returns(scored, dates, synthetic_config())
    assert result["cost"].sum() == pytest.approx(0.0021)
    assert result["turnover"].sum() == 2.0
    assert (result["net_return"] <= result["gross_return"]).all()

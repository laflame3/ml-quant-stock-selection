import pandas as pd
import pytest

from ml_quant.metrics import cross_sectional_ic, return_summary


def test_cross_sectional_rank_ic_known_order() -> None:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01"] * 4),
            "score": [1.0, 2.0, 3.0, 4.0],
            "forward_return": [-0.02, 0.00, 0.01, 0.03],
        }
    )
    result = cross_sectional_ic(frame)
    assert result.loc[0, "rank_ic"] == pytest.approx(1.0)


def test_higher_cost_reduces_return() -> None:
    low_cost = pd.DataFrame(
        {"net_return": [0.01, 0.02], "cost": [0.0, 0.0], "turnover": [1.0, 1.0]}
    )
    high_cost = low_cost.copy()
    high_cost["net_return"] -= 0.005
    high_cost["cost"] = 0.005
    assert (
        return_summary(high_cost, 52)["total_return"] < return_summary(low_cost, 52)["total_return"]
    )

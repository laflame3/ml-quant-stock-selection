from __future__ import annotations

import numpy as np
import pandas as pd


def cross_sectional_ic(scored: pd.DataFrame) -> pd.DataFrame:
    """Calculate daily Pearson IC and Spearman Rank IC."""
    rows: list[dict[str, float | pd.Timestamp]] = []
    for date, cross_section in scored.groupby("date", sort=True):
        valid = cross_section[["score", "forward_return"]].dropna()
        if len(valid) < 3 or valid["score"].nunique() < 2:
            continue
        rows.append(
            {
                "date": pd.Timestamp(date),
                "ic": float(valid["score"].corr(valid["forward_return"], method="pearson")),
                "rank_ic": float(
                    valid["score"].corr(valid["forward_return"], method="spearman")
                ),
            }
        )
    return pd.DataFrame(rows, columns=["date", "ic", "rank_ic"])


def compound_return(returns: pd.Series) -> float:
    return float((1 + returns).prod() - 1) if len(returns) else 0.0


def return_summary(returns: pd.DataFrame, periods_per_year: float) -> dict[str, float | int]:
    net = returns["net_return"]
    equity = (1 + net).cumprod()
    drawdown = equity / equity.cummax() - 1
    volatility = float(net.std(ddof=1))
    sharpe = (
        float(np.sqrt(periods_per_year) * net.mean() / volatility) if volatility > 0 else 0.0
    )
    return {
        "observations": int(len(net)),
        "total_return": compound_return(net),
        "annualized_sharpe": sharpe,
        "max_drawdown": float(drawdown.min()) if len(drawdown) else 0.0,
        "total_cost": float(returns["cost"].sum()),
        "average_turnover": float(returns["turnover"].mean()) if len(returns) else 0.0,
    }

from __future__ import annotations

import numpy as np
import pandas as pd


def cross_sectional_ic(scored: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | pd.Timestamp]] = []
    for date, cross_section in scored.groupby("date", sort=True):
        valid = cross_section[["score", "forward_return"]].dropna()
        if len(valid) < 3 or valid["score"].nunique() < 2 or valid["forward_return"].nunique() < 2:
            continue
        rows.append(
            {
                "date": pd.Timestamp(date),
                "ic": float(valid["score"].corr(valid["forward_return"], method="pearson")),
                "rank_ic": float(valid["score"].corr(valid["forward_return"], method="spearman")),
            }
        )
    return pd.DataFrame(rows, columns=["date", "ic", "rank_ic"])


def compound_return(returns: pd.Series) -> float:
    return float((1 + returns).prod() - 1) if len(returns) else 0.0


def return_summary(returns: pd.DataFrame, periods_per_year: float) -> dict[str, float | int]:
    net = returns["net_return"].astype(float)
    equity = (1 + net).cumprod()
    drawdown = equity / equity.cummax() - 1
    volatility = float(net.std(ddof=1))
    years = len(net) / periods_per_year if periods_per_year else 0
    total = compound_return(net)
    cagr = float((1 + total) ** (1 / years) - 1) if years > 0 and total > -1 else -1.0
    sharpe = float(np.sqrt(periods_per_year) * net.mean() / volatility) if volatility > 0 else 0.0
    return {
        "observations": int(len(net)),
        "total_return": total,
        "cagr": cagr,
        "annualized_volatility": float(np.sqrt(periods_per_year) * volatility),
        "annualized_sharpe": sharpe,
        "max_drawdown": float(drawdown.min()) if len(drawdown) else 0.0,
        "win_rate": float((net > 0).mean()) if len(net) else 0.0,
        "total_cost": float(returns["cost"].sum()),
        "average_turnover": float(returns["turnover"].mean()) if len(returns) else 0.0,
    }


def ic_summary(ic: pd.DataFrame) -> dict[str, float | int | None]:
    if ic.empty:
        return {"observations": 0, "mean_ic": None, "mean_rank_ic": None, "rank_icir": None}
    rank_std = float(ic["rank_ic"].std(ddof=1))
    return {
        "observations": int(len(ic)),
        "mean_ic": float(ic["ic"].mean()),
        "mean_rank_ic": float(ic["rank_ic"].mean()),
        "rank_icir": float(ic["rank_ic"].mean() / rank_std) if rank_std > 0 else 0.0,
    }

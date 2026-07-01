from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ResearchConfig
from .data import make_synthetic_panel
from .factors import FEATURE_COLUMNS, build_features
from .split import temporal_split


def _portfolio_returns(scored: pd.DataFrame, top_n: int, cost_bps: float) -> pd.DataFrame:
    rows: list[dict[str, float | pd.Timestamp]] = []
    previous: set[str] = set()
    for date, cross_section in scored.groupby("date", sort=True):
        eligible = cross_section.dropna(subset=["score", "forward_return"])
        selected = eligible.nlargest(top_n, "score")
        current = set(selected["asset"])
        turnover = len(current.symmetric_difference(previous)) / max(top_n, 1)
        gross = float(selected["forward_return"].mean()) if current else 0.0
        cost = turnover * cost_bps / 10_000
        rows.append(
            {
                "date": pd.Timestamp(date),
                "gross_return": gross,
                "cost": cost,
                "net_return": gross - cost,
            }
        )
        previous = current
    return pd.DataFrame(rows)


def _summary(returns: pd.DataFrame) -> dict[str, float | int]:
    net = returns["net_return"]
    equity = (1 + net).cumprod()
    drawdown = equity / equity.cummax() - 1
    volatility = float(net.std(ddof=1))
    sharpe = float(np.sqrt(252) * net.mean() / volatility) if volatility > 0 else 0.0
    return {
        "observations": int(len(net)),
        "total_return": float(equity.iloc[-1] - 1) if len(equity) else 0.0,
        "annualized_sharpe": sharpe,
        "max_drawdown": float(drawdown.min()) if len(drawdown) else 0.0,
        "total_cost": float(returns["cost"].sum()),
    }


def run_baseline(config: ResearchConfig, output_dir: str | Path) -> dict[str, object]:
    config.validate()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    panel = make_synthetic_panel(config.periods, config.assets, config.seed)
    featured = build_features(panel, config.horizon).dropna(subset=["forward_return"])
    split = temporal_split(featured, config.train_fraction, config.validation_fraction)

    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]
    )
    train = split.train.dropna(subset=["forward_return"])
    pipeline.fit(train[FEATURE_COLUMNS], train["forward_return"])
    test = split.test.copy()
    test["score"] = pipeline.predict(test[FEATURE_COLUMNS])
    returns = _portfolio_returns(test, config.top_n, config.transaction_cost_bps)
    metrics: dict[str, object] = {
        "data_kind": "deterministic synthetic fixture; not market evidence",
        "model": "ridge",
        "features": FEATURE_COLUMNS,
        "config": asdict(config),
        "test_start": str(test["date"].min().date()),
        "test_end": str(test["date"].max().date()),
        **_summary(returns),
    }
    returns.to_csv(output / "portfolio_returns.csv", index=False)
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metrics

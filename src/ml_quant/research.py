from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ResearchConfig
from .data import make_synthetic_panel
from .factors import FEATURE_COLUMNS, build_features
from .metrics import compound_return, cross_sectional_ic, return_summary
from .split import temporal_split


def _portfolio_returns(
    scored: pd.DataFrame, top_n: int, cost_bps: float, rebalance_every: int
) -> pd.DataFrame:
    rows: list[dict[str, float | pd.Timestamp]] = []
    previous: set[str] = set()
    dates = sorted(scored["date"].dropna().unique())[::rebalance_every]
    for date in dates:
        cross_section = scored[scored["date"] == date]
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
                "turnover": turnover,
            }
        )
        previous = current
    return pd.DataFrame(rows)


def _make_model(name: str, seed: int) -> Pipeline:
    estimator = (
        Ridge(alpha=1.0)
        if name == "ridge"
        else RandomForestRegressor(
            n_estimators=100, max_depth=4, min_samples_leaf=5, random_state=seed, n_jobs=1
        )
    )
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def _score_model(model: Pipeline, frame: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    scored = frame.copy()
    scored["score"] = model.predict(scored[FEATURE_COLUMNS])
    ic = cross_sectional_ic(scored)
    mean_rank_ic = float(ic["rank_ic"].mean()) if len(ic) else float("-inf")
    return scored, mean_rank_ic


def run_baseline(config: ResearchConfig, output_dir: str | Path) -> dict[str, object]:
    config.validate()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    panel = make_synthetic_panel(config.periods, config.assets, config.seed)
    featured = build_features(panel, config.horizon).dropna(subset=["forward_return"])
    split = temporal_split(featured, config.train_fraction, config.validation_fraction)

    train = split.train.dropna(subset=["forward_return"])
    validation_scores: dict[str, float] = {}
    models: dict[str, Pipeline] = {}
    for name in ("ridge", "random_forest"):
        model = _make_model(name, config.seed)
        model.fit(train[FEATURE_COLUMNS], train["forward_return"])
        _, validation_rank_ic = _score_model(model, split.validation)
        validation_scores[name] = validation_rank_ic
        models[name] = model
    selected_name = max(validation_scores, key=validation_scores.get)
    selected_model = models[selected_name]
    test, test_rank_ic = _score_model(selected_model, split.test)
    ic = cross_sectional_ic(test)
    returns = _portfolio_returns(
        test, config.top_n, config.transaction_cost_bps, rebalance_every=config.horizon
    )
    evaluation_dates = set(returns["date"])
    benchmark = (
        test[test["date"].isin(evaluation_dates)]
        .groupby("date", sort=True)["forward_return"]
        .mean()
    )
    metrics: dict[str, object] = {
        "data_kind": "deterministic synthetic fixture; not market evidence",
        "model_selection": "highest validation mean rank IC; test untouched during selection",
        "validation_mean_rank_ic": validation_scores,
        "selected_model": selected_name,
        "features": FEATURE_COLUMNS,
        "config": asdict(config),
        "test_start": str(test["date"].min().date()),
        "test_end": str(test["date"].max().date()),
        "test_mean_ic": float(ic["ic"].mean()) if len(ic) else None,
        "test_mean_rank_ic": test_rank_ic,
        "equal_weight_benchmark_total_return": compound_return(benchmark),
        **return_summary(returns, periods_per_year=252 / config.horizon),
    }
    returns.to_csv(output / "portfolio_returns.csv", index=False)
    ic.to_csv(output / "daily_ic.csv", index=False)
    test[["date", "asset", "score", "forward_return"]].to_csv(
        output / "test_predictions.csv", index=False
    )
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metrics

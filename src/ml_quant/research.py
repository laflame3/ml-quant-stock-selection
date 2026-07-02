from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ResearchConfig
from .data import load_market_panel, make_synthetic_panel, sha256_file
from .factors import FEATURE_COLUMNS, build_features
from .metrics import cross_sectional_ic, ic_summary, return_summary
from .reporting import write_equity_svg
from .split import TemporalSplit, purged_temporal_split


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _portfolio_returns(
    scored: pd.DataFrame, top_n: int, config: ResearchConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, float | pd.Timestamp]] = []
    holdings: list[dict[str, float | str | pd.Timestamp]] = []
    previous: dict[str, float] = {}
    dates = sorted(scored["date"].dropna().unique())[:: config.horizon]
    for index, date in enumerate(dates):
        eligible = scored[scored["date"] == date].dropna(subset=["score", "forward_return"])
        selected = eligible.nlargest(min(top_n, len(eligible)), "score")
        weight = 1 / len(selected) if len(selected) else 0.0
        current = {str(asset): weight for asset in selected["asset"]}
        assets = set(previous) | set(current)
        buy_turnover = sum(max(current.get(a, 0.0) - previous.get(a, 0.0), 0.0) for a in assets)
        sell_turnover = sum(max(previous.get(a, 0.0) - current.get(a, 0.0), 0.0) for a in assets)
        # The final period is liquidated at its recorded exit open.
        liquidation = 1.0 if index == len(dates) - 1 and current else 0.0
        sell_for_cost = sell_turnover + liquidation
        traded = buy_turnover + sell_for_cost
        costs = config.costs
        cost = (
            traded * (costs.commission_bps + costs.slippage_bps)
            + sell_for_cost * costs.stamp_duty_bps
        ) / 10_000
        gross = float(selected["forward_return"].mean()) if len(selected) else 0.0
        rows.append(
            {
                "date": pd.Timestamp(date),
                "entry_date": selected["entry_date"].min() if len(selected) else pd.NaT,
                "exit_date": selected["exit_date"].max() if len(selected) else pd.NaT,
                "gross_return": gross,
                "cost": cost,
                "net_return": gross - cost,
                "buy_turnover": buy_turnover,
                "sell_turnover": sell_for_cost,
                "turnover": traded,
                "holdings": len(selected),
            }
        )
        for record in selected[["asset", "score", "forward_return"]].to_dict("records"):
            holdings.append({"date": pd.Timestamp(date), "weight": weight, **record})
        previous = current
    return pd.DataFrame(rows), pd.DataFrame(holdings)


def _make_model(name: str, seed: int) -> Pipeline:
    estimators = {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=150, max_depth=5, min_samples_leaf=5, random_state=seed, n_jobs=1
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=100, max_depth=4, min_samples_leaf=10, random_state=seed
        ),
    }
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimators[name]),
        ]
    )


def _score_model(model: Pipeline, frame: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    scored = frame.copy()
    scored["score"] = model.predict(scored[FEATURE_COLUMNS])
    ic = cross_sectional_ic(scored)
    mean_rank_ic = float(ic["rank_ic"].mean()) if len(ic) else float("-inf")
    return scored, mean_rank_ic


def _load_panel(config: ResearchConfig) -> tuple[pd.DataFrame, str, str | None]:
    if config.data_kind == "synthetic":
        return (
            make_synthetic_panel(config.periods, config.assets, config.seed),
            "deterministic synthetic fixture; software evidence only",
            None,
        )
    panel = load_market_panel(config.data_path, config.data_sha256)
    return panel, "historical market sample; research/education only", sha256_file(config.data_path)


def _benchmark_returns(
    test: pd.DataFrame, dates: set[pd.Timestamp], config: ResearchConfig
) -> pd.DataFrame:
    benchmark = (
        test[test["date"].isin(dates)]
        .groupby("date", sort=True)["forward_return"]
        .mean()
        .rename("net_return")
    )
    result = benchmark.reset_index()
    result["gross_return"] = result["net_return"]
    result["turnover"] = 0.0
    result["cost"] = 0.0
    if len(result):
        buy_cost = (config.costs.commission_bps + config.costs.slippage_bps) / 10_000
        sell_cost = (
            config.costs.commission_bps + config.costs.slippage_bps + config.costs.stamp_duty_bps
        ) / 10_000
        result.loc[result.index[0], ["turnover", "cost"]] = [1.0, buy_cost]
        result.loc[result.index[-1], "turnover"] += 1.0
        result.loc[result.index[-1], "cost"] += sell_cost
        result["net_return"] = result["gross_return"] - result["cost"]
    return result


def _quantile_returns(test: pd.DataFrame) -> pd.DataFrame:
    ranked = test.copy()
    percentile = ranked.groupby("date")["score"].rank(method="first", pct=True)
    ranked["quantile"] = np.ceil(percentile * 5).clip(1, 5).astype(int)
    return ranked.groupby(["date", "quantile"], as_index=False)["forward_return"].mean()


def _walk_forward(featured: pd.DataFrame, config: ResearchConfig, model_name: str) -> pd.DataFrame:
    """Evaluate a frozen model family with expanding, purged training windows."""
    dates = pd.DatetimeIndex(sorted(featured["date"].unique()))
    initial = int(len(dates) * config.train_fraction)
    step = max(config.horizon * 4, (len(dates) - initial) // 3)
    rows: list[dict[str, object]] = []
    for fold, start in enumerate(range(initial, len(dates), step), start=1):
        test_start = pd.Timestamp(dates[start])
        test_end = pd.Timestamp(dates[min(start + step, len(dates)) - 1])
        train = featured[(featured["date"] < test_start) & (featured["exit_date"] < test_start)]
        test = featured[(featured["date"] >= test_start) & (featured["date"] <= test_end)].dropna(
            subset=["forward_return"]
        )
        if train.empty or test["date"].nunique() < config.horizon * 2:
            continue
        model = _make_model(model_name, config.seed + fold)
        model.fit(train[FEATURE_COLUMNS], train["forward_return"])
        scored, rank_ic = _score_model(model, test)
        returns, _ = _portfolio_returns(scored, config.top_n, config)
        summary = return_summary(returns, 252 / config.horizon)
        rows.append(
            {
                "fold": fold,
                "train_start": train["date"].min(),
                "train_end": train["date"].max(),
                "test_start": test_start,
                "test_end": test_end,
                "mean_rank_ic": rank_ic,
                "net_total_return": summary["total_return"],
                "observations": summary["observations"],
            }
        )
    return pd.DataFrame(rows)


def run_baseline(config: ResearchConfig, output_dir: str | Path) -> dict[str, object]:
    config.validate()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    panel, data_description, data_sha = _load_panel(config)
    featured = build_features(panel, config.horizon).dropna(
        subset=FEATURE_COLUMNS + ["forward_return"]
    )
    split: TemporalSplit = purged_temporal_split(
        featured, config.train_fraction, config.validation_fraction
    )

    validation_scores: dict[str, float] = {}
    models: dict[str, Pipeline] = {}
    for name in config.models:
        model = _make_model(name, config.seed)
        model.fit(split.train[FEATURE_COLUMNS], split.train["forward_return"])
        _, validation_rank_ic = _score_model(model, split.validation)
        validation_scores[name] = validation_rank_ic
        models[name] = model
    selected_name = max(validation_scores, key=lambda name: validation_scores[name])
    test, test_rank_ic = _score_model(models[selected_name], split.test)
    ic = cross_sectional_ic(test)
    returns, holdings = _portfolio_returns(test, config.top_n, config)
    evaluation_dates = set(pd.to_datetime(returns["date"]))
    benchmark = _benchmark_returns(test, evaluation_dates, config)
    quantiles = _quantile_returns(test[test["date"].isin(evaluation_dates)])
    walk_forward = _walk_forward(featured, config, selected_name)
    periods_per_year = 252 / config.horizon
    portfolio_summary = return_summary(returns, periods_per_year)
    benchmark_summary = return_summary(benchmark, periods_per_year)
    metrics: dict[str, object] = {
        "data_kind": data_description,
        "data_sha256": data_sha,
        "execution_contract": "features at close t; enter open t+1; exit open t+1+horizon",
        "split_contract": "chronological with labels purged at validation and test boundaries",
        "model_selection": "highest validation mean rank IC; test untouched during selection",
        "validation_mean_rank_ic": validation_scores,
        "selected_model": selected_name,
        "features": FEATURE_COLUMNS,
        "config": asdict(config),
        "train_end": str(split.train["date"].max().date()),
        "validation_start": str(split.validation_start.date()),
        "test_start": str(split.test_start.date()),
        "test_end": str(split.test["exit_date"].max().date()),
        "test_mean_rank_ic": test_rank_ic,
        "ic": ic_summary(ic),
        "portfolio": portfolio_summary,
        "equal_weight_benchmark": benchmark_summary,
        "cash_benchmark_total_return": 0.0,
        "excess_total_return": portfolio_summary["total_return"]
        - benchmark_summary["total_return"],
        "walk_forward_folds": int(len(walk_forward)),
        "walk_forward_mean_rank_ic": (
            float(walk_forward["mean_rank_ic"].mean()) if len(walk_forward) else None
        ),
    }
    metadata = {
        "git_sha": _git_sha(),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "config": asdict(config),
        "data_sha256": data_sha,
    }
    returns.to_csv(output / "portfolio_returns.csv", index=False)
    benchmark.to_csv(output / "benchmark_returns.csv", index=False)
    holdings.to_csv(output / "holdings.csv", index=False)
    ic.to_csv(output / "daily_ic.csv", index=False)
    quantiles.to_csv(output / "quantile_returns.csv", index=False)
    walk_forward.to_csv(output / "walk_forward.csv", index=False)
    test[["date", "entry_date", "exit_date", "asset", "score", "forward_return"]].to_csv(
        output / "test_predictions.csv", index=False
    )
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_equity_svg(returns, benchmark, output / "equity.svg")
    return metrics


def run_sensitivity(config: ResearchConfig, output_dir: str | Path) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    for top_n in sorted({1, config.top_n, min(config.top_n + 2, config.assets - 1)}):
        for slippage in (0.0, config.costs.slippage_bps, config.costs.slippage_bps * 2):
            scenario = replace(
                config,
                top_n=top_n,
                costs=replace(config.costs, slippage_bps=slippage),
            )
            scenario_dir = Path(output_dir) / f"top{top_n}_slippage{slippage:g}"
            metrics = run_baseline(scenario, scenario_dir)
            rows.append(
                {
                    "top_n": top_n,
                    "slippage_bps": slippage,
                    "total_return": metrics["portfolio"]["total_return"],  # type: ignore[index]
                    "sharpe": metrics["portfolio"]["annualized_sharpe"],  # type: ignore[index]
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(Path(output_dir) / "sensitivity.csv", index=False)
    return result

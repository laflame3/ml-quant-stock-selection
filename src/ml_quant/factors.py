from __future__ import annotations

import pandas as pd

FEATURE_COLUMNS = [
    "momentum_5",
    "momentum_20",
    "momentum_60",
    "volatility_20",
    "volatility_60",
    "volume_ratio_5_20",
    "intraday_reversal",
]


def build_features(panel: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """Build close-t features for an open-(t+1) to open-(t+1+horizon) label."""
    data = panel.sort_values(["asset", "date"]).copy()
    grouped = data.groupby("asset", sort=False, group_keys=False)
    data["daily_return"] = grouped["close"].pct_change(fill_method=None)
    data["momentum_5"] = grouped["close"].pct_change(5, fill_method=None)
    data["momentum_20"] = grouped["close"].pct_change(20, fill_method=None)
    data["momentum_60"] = grouped["close"].pct_change(60, fill_method=None)
    data["volatility_20"] = grouped["daily_return"].transform(
        lambda values: values.rolling(20, min_periods=20).std()
    )
    data["volatility_60"] = grouped["daily_return"].transform(
        lambda values: values.rolling(60, min_periods=60).std()
    )
    volume_5 = grouped["volume"].transform(lambda values: values.rolling(5).mean())
    volume_20 = grouped["volume"].transform(lambda values: values.rolling(20).mean())
    data["volume_ratio_5_20"] = volume_5 / volume_20
    data["intraday_reversal"] = data["close"] / data["open"] - 1

    data["entry_date"] = grouped["date"].shift(-1)
    data["exit_date"] = grouped["date"].shift(-(horizon + 1))
    entry_open = grouped["open"].shift(-1)
    exit_open = grouped["open"].shift(-(horizon + 1))
    data["forward_return"] = exit_open / entry_open - 1
    return data.sort_values(["date", "asset"]).reset_index(drop=True)

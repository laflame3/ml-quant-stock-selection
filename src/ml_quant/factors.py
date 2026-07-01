from __future__ import annotations

import pandas as pd

FEATURE_COLUMNS = ["momentum_5", "momentum_20", "volatility_20", "volume_ratio_5_20"]


def build_features(panel: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """Build trailing features and a strictly forward return label per asset."""
    data = panel.sort_values(["asset", "date"]).copy()
    grouped = data.groupby("asset", sort=False, group_keys=False)
    data["daily_return"] = grouped["close"].pct_change()
    data["momentum_5"] = grouped["close"].pct_change(5)
    data["momentum_20"] = grouped["close"].pct_change(20)
    data["volatility_20"] = grouped["daily_return"].transform(
        lambda values: values.rolling(20, min_periods=20).std()
    )
    volume_5 = grouped["volume"].transform(lambda values: values.rolling(5).mean())
    volume_20 = grouped["volume"].transform(lambda values: values.rolling(20).mean())
    data["volume_ratio_5_20"] = volume_5 / volume_20
    data["forward_return"] = grouped["close"].shift(-horizon) / data["close"] - 1
    return data.sort_values(["date", "asset"]).reset_index(drop=True)

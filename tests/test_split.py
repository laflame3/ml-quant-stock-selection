import pandas as pd

from ml_quant.data import make_synthetic_panel
from ml_quant.factors import FEATURE_COLUMNS, build_features
from ml_quant.split import purged_temporal_split


def test_labels_are_purged_at_evaluation_boundaries() -> None:
    featured = build_features(make_synthetic_panel(180, 8), horizon=5).dropna(
        subset=FEATURE_COLUMNS + ["forward_return"]
    )
    split = purged_temporal_split(featured)
    assert pd.to_datetime(split.train["exit_date"]).max() < split.validation_start
    assert pd.to_datetime(split.validation["exit_date"]).max() < split.test_start
    assert split.validation["date"].min() == split.validation_start
    assert split.test["date"].min() == split.test_start


def test_signal_executes_at_next_open() -> None:
    panel = make_synthetic_panel(100, 3)
    featured = build_features(panel, horizon=5)
    asset = featured[featured["asset"] == "ASSET_00"].reset_index(drop=True)
    raw = panel[panel["asset"] == "ASSET_00"].sort_values("date").reset_index(drop=True)
    row = asset.iloc[30]
    expected = raw.loc[36, "open"] / raw.loc[31, "open"] - 1
    assert row["entry_date"] == raw.loc[31, "date"]
    assert row["exit_date"] == raw.loc[36, "date"]
    assert row["forward_return"] == expected

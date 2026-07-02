import pandas as pd

from ml_quant.data import make_synthetic_panel
from ml_quant.factors import FEATURE_COLUMNS, build_features


def test_future_rows_do_not_change_historical_features() -> None:
    panel = make_synthetic_panel(periods=100, assets=4, seed=5)
    cutoff = panel["date"].drop_duplicates().sort_values().iloc[69]
    short = panel[panel["date"] <= cutoff]
    short_features = build_features(short).loc[:, ["date", "asset", *FEATURE_COLUMNS]]
    full_features = build_features(panel)
    comparable = full_features[full_features["date"] <= cutoff].loc[
        :, ["date", "asset", *FEATURE_COLUMNS]
    ]
    pd.testing.assert_frame_equal(
        short_features.reset_index(drop=True), comparable.reset_index(drop=True)
    )

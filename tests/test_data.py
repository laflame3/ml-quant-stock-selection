import pandas as pd
import pytest

from ml_quant.data import make_synthetic_panel, validate_panel


def test_synthetic_panel_is_deterministic() -> None:
    left = make_synthetic_panel(periods=80, assets=3, seed=11)
    right = make_synthetic_panel(periods=80, assets=3, seed=11)
    pd.testing.assert_frame_equal(left, right)


def test_duplicate_asset_date_is_rejected() -> None:
    panel = make_synthetic_panel(periods=80, assets=3)
    duplicate = pd.concat([panel, panel.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_panel(duplicate)

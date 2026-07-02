import pandas as pd
import pytest

from ml_quant.data import load_market_panel, make_synthetic_panel, sha256_file, validate_panel


def test_synthetic_panel_is_deterministic() -> None:
    left = make_synthetic_panel(periods=80, assets=3, seed=11)
    right = make_synthetic_panel(periods=80, assets=3, seed=11)
    pd.testing.assert_frame_equal(left, right)


def test_duplicate_asset_date_is_rejected() -> None:
    panel = make_synthetic_panel(periods=80, assets=3)
    duplicate = pd.concat([panel, panel.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_panel(duplicate)


def test_checksum_mismatch_is_rejected(tmp_path) -> None:
    path = tmp_path / "panel.csv"
    make_synthetic_panel(periods=80, assets=3).to_csv(path, index=False)
    assert len(sha256_file(path)) == 64
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_market_panel(path, "0" * 64)


def test_tabular_checksum_is_newline_independent(tmp_path) -> None:
    lf = tmp_path / "lf.csv"
    crlf = tmp_path / "crlf.csv"
    lf.write_bytes(b"a,b\n1,2\n")
    crlf.write_bytes(b"a,b\r\n1,2\r\n")
    assert sha256_file(lf) == sha256_file(crlf)

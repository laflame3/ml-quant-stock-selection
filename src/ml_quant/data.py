from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"date", "asset", "open", "high", "low", "close", "volume"}


def validate_panel(data: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")

    panel = data.copy()
    panel["date"] = pd.to_datetime(panel["date"], errors="raise")
    panel = panel.sort_values(["date", "asset"]).reset_index(drop=True)
    if panel.duplicated(["date", "asset"]).any():
        raise ValueError("duplicate date/asset rows")
    if panel[list(REQUIRED_COLUMNS - {"date", "asset"})].isna().any().any():
        raise ValueError("market columns contain missing values")
    if (panel[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("prices must be positive")
    if (panel["volume"] < 0).any():
        raise ValueError("volume cannot be negative")
    if (panel["high"] < panel[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("high is inconsistent with OHLC")
    if (panel["low"] > panel[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("low is inconsistent with OHLC")
    return panel


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_market_panel(path: str | Path, expected_sha256: str | None = None) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"market sample not found: {source}")
    actual = sha256_file(source)
    if expected_sha256 and actual.lower() != expected_sha256.lower():
        raise ValueError(f"data checksum mismatch: expected {expected_sha256}, got {actual}")
    return validate_panel(pd.read_csv(source))


def make_synthetic_panel(periods: int = 180, assets: int = 8, seed: int = 7) -> pd.DataFrame:
    """Create deterministic non-market data for tests and CI only."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=periods)
    frames: list[pd.DataFrame] = []
    market = rng.normal(0.0003, 0.008, periods)
    for index in range(assets):
        idiosyncratic = rng.normal(0, 0.006 + index * 0.0003, periods)
        drift = (index - assets / 2) * 0.00003
        returns = market + idiosyncratic + drift
        close = (80 + index * 5) * np.exp(np.cumsum(returns))
        overnight = rng.normal(0, 0.0015, periods)
        open_price = close * np.exp(overnight)
        spread = np.abs(rng.normal(0.004, 0.001, periods))
        high = np.maximum(open_price, close) * (1 + spread)
        low = np.minimum(open_price, close) * (1 - spread)
        volume = rng.integers(100_000, 2_000_000, periods)
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "asset": f"ASSET_{index:02d}",
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                }
            )
        )
    return validate_panel(pd.concat(frames, ignore_index=True))

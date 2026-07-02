from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TemporalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def temporal_split(
    data: pd.DataFrame, train_fraction: float = 0.6, validation_fraction: float = 0.2
) -> TemporalSplit:
    dates = pd.Index(sorted(data["date"].dropna().unique()))
    train_end = int(len(dates) * train_fraction)
    validation_end = int(len(dates) * (train_fraction + validation_fraction))
    if train_end == 0 or validation_end <= train_end or validation_end >= len(dates):
        raise ValueError("not enough dates for requested temporal split")
    train_dates = set(dates[:train_end])
    validation_dates = set(dates[train_end:validation_end])
    test_dates = set(dates[validation_end:])
    return TemporalSplit(
        train=data[data["date"].isin(train_dates)].copy(),
        validation=data[data["date"].isin(validation_dates)].copy(),
        test=data[data["date"].isin(test_dates)].copy(),
    )

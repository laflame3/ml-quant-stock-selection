from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TemporalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    validation_start: pd.Timestamp
    test_start: pd.Timestamp


def purged_temporal_split(
    data: pd.DataFrame, train_fraction: float = 0.6, validation_fraction: float = 0.2
) -> TemporalSplit:
    """Chronological split that removes labels crossing either evaluation boundary."""
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(data["date"]).dropna().unique()))
    train_end = int(len(dates) * train_fraction)
    validation_end = int(len(dates) * (train_fraction + validation_fraction))
    if train_end == 0 or validation_end <= train_end or validation_end >= len(dates):
        raise ValueError("not enough dates for requested temporal split")
    validation_start = pd.Timestamp(dates[train_end])
    test_start = pd.Timestamp(dates[validation_end])
    train = data[(data["date"] < validation_start) & (data["exit_date"] < validation_start)].copy()
    validation = data[
        (data["date"] >= validation_start)
        & (data["date"] < test_start)
        & (data["exit_date"] < test_start)
    ].copy()
    test = data[data["date"] >= test_start].dropna(subset=["exit_date", "forward_return"]).copy()
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("purging left an empty split")
    return TemporalSplit(train, validation, test, validation_start, test_start)


# Compatibility alias for callers of the P0 API.
temporal_split = purged_temporal_split

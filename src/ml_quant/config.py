from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ResearchConfig:
    seed: int = 7
    periods: int = 180
    assets: int = 8
    train_fraction: float = 0.6
    validation_fraction: float = 0.2
    horizon: int = 5
    top_n: int = 2
    transaction_cost_bps: float = 10.0

    def validate(self) -> None:
        if self.periods < 80:
            raise ValueError("periods must be at least 80")
        if self.assets < 3:
            raise ValueError("assets must be at least 3")
        if not 0 < self.train_fraction < 1:
            raise ValueError("train_fraction must be between 0 and 1")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1")
        if self.train_fraction + self.validation_fraction >= 1:
            raise ValueError("train and validation fractions must leave a test period")
        if self.horizon < 1:
            raise ValueError("horizon must be positive")
        if not 1 <= self.top_n < self.assets:
            raise ValueError("top_n must be positive and smaller than assets")
        if self.transaction_cost_bps < 0:
            raise ValueError("transaction costs cannot be negative")


def load_config(path: str | Path) -> ResearchConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    config = ResearchConfig(**raw)
    config.validate()
    return config

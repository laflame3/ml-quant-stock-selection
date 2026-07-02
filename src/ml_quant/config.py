from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class CostConfig:
    commission_bps: float = 3.0
    stamp_duty_bps: float = 5.0
    slippage_bps: float = 5.0

    def validate(self) -> None:
        if min(self.commission_bps, self.stamp_duty_bps, self.slippage_bps) < 0:
            raise ValueError("cost assumptions cannot be negative")


@dataclass(frozen=True)
class ResearchConfig:
    seed: int = 7
    data_path: str = "data/sample/qlib_csi300_2018_2019.csv"
    data_sha256: str | None = None
    data_kind: str = "market_sample"
    periods: int = 180
    assets: int = 8
    train_fraction: float = 0.6
    validation_fraction: float = 0.2
    horizon: int = 5
    top_n: int = 3
    costs: CostConfig = field(default_factory=CostConfig)
    models: tuple[str, ...] = ("ridge", "random_forest")

    def validate(self) -> None:
        if self.data_kind not in {"market_sample", "synthetic"}:
            raise ValueError("data_kind must be market_sample or synthetic")
        if self.periods < 80 or self.assets < 3:
            raise ValueError("synthetic data requires at least 80 periods and 3 assets")
        if not 0 < self.train_fraction < 1 or not 0 < self.validation_fraction < 1:
            raise ValueError("split fractions must be between 0 and 1")
        if self.train_fraction + self.validation_fraction >= 1:
            raise ValueError("train and validation fractions must leave a test period")
        if self.horizon < 1:
            raise ValueError("horizon must be positive")
        if self.top_n < 1:
            raise ValueError("top_n must be positive")
        allowed = {"ridge", "random_forest", "hist_gradient_boosting"}
        if not self.models or not set(self.models).issubset(allowed):
            raise ValueError(f"models must be selected from {sorted(allowed)}")
        self.costs.validate()


def load_config(path: str | Path) -> ResearchConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    raw["costs"] = CostConfig(**raw.get("costs", {}))
    raw["models"] = tuple(raw.get("models", ResearchConfig.models))
    config = ResearchConfig(**raw)
    config.validate()
    return config

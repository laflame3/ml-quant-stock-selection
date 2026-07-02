import pytest

from ml_quant.config import CostConfig, ResearchConfig


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"data_kind": "unknown"}, "data_kind"),
        ({"periods": 20}, "80 periods"),
        ({"train_fraction": 0.9, "validation_fraction": 0.2}, "leave a test"),
        ({"horizon": 0}, "horizon"),
        ({"top_n": 0}, "top_n"),
        ({"models": ("lstm",)}, "models"),
    ],
)
def test_invalid_research_config_is_rejected(changes, message) -> None:
    values = {"data_kind": "synthetic"}
    values.update(changes)
    with pytest.raises(ValueError, match=message):
        ResearchConfig(**values).validate()


def test_negative_cost_is_rejected() -> None:
    with pytest.raises(ValueError, match="cost assumptions"):
        CostConfig(slippage_bps=-1).validate()

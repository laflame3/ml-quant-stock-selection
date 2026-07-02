# ML Quantitative Stock Selection Research

A leakage-aware, reproducible baseline for cross-sectional stock-selection research.

## Current status

This repository is being rebuilt from a research scaffold into a verifiable experiment. The
current pipeline includes deterministic synthetic panel data, trailing factors, chronological
train/validation/test splits, validation-only selection between Ridge and Random Forest, a
cost-aware non-overlapping Top-N evaluation, cross-sectional IC metrics, tests, and CI.

The synthetic run proves that the software pipeline works; it does **not** demonstrate investment
performance. Earlier README figures such as IC, annualized return, and Sharpe were not backed by
committed data or artifacts and are therefore not presented as verified results.

The original Random Forest, XGBoost, LSTM, Transformer, and Backtrader modules remain under
`src/` as legacy research scaffolding. They are not part of the verified P0 path yet.

## Reproduce the P0 baseline

Requirements: [uv](https://docs.astral.sh/uv/) and Git.

```powershell
uv python install 3.11
uv sync --locked --group dev
uv run ruff check .
uv run pytest -q
uv run ml-quant validate --config configs/baseline.yaml
uv run ml-quant run --config configs/baseline.yaml --output results/smoke
```

The run writes `metrics.json`, `portfolio_returns.csv`, `daily_ic.csv`, and
`test_predictions.csv`. Generated results are ignored until a canonical market-data experiment is
reviewed and deliberately committed.

## Methodological contract

- Features use current and trailing observations only.
- Labels use explicitly forward returns.
- Splits are chronological.
- Imputation and scaling are fitted on training data only through a scikit-learn pipeline.
- Model selection uses validation mean Rank IC; the test period is untouched during selection.
- Rebalance observations are spaced by the forward-return horizon to avoid overlapping PnL periods.
- Portfolio results include turnover-based transaction costs.
- CI uses deterministic synthetic data and does not require API credentials.

## Next milestones

1. Add a licensed, versioned market-data sample and checksum.
2. Define point-in-time universe membership and tradability rules.
3. Add IC, Rank IC, quantile returns, benchmarks, and walk-forward evaluation.
4. Compare tree models under identical splits and cost assumptions.
5. Add deep-learning models only if they improve a frozen out-of-sample protocol.

## Limitations

The P0 fixture omits survivorship bias, suspensions, price limits, corporate actions, benchmark
membership changes, and realistic market impact. Nothing in this repository is investment advice.

## License

Code is released under the MIT License. Data sources may have separate terms and must be documented
before market data is distributed.

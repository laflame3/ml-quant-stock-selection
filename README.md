# Leakage-aware A-share stock-selection research

[![CI](https://github.com/laflame3/ml-quant-stock-selection/actions/workflows/ci.yml/badge.svg)](https://github.com/laflame3/ml-quant-stock-selection/actions/workflows/ci.yml)

A compact, reproducible cross-sectional ML experiment that asks a deliberately
uncomfortable question: do seven simple price/volume factors select stocks
better than an equal-weight baseline after realistic first-order costs?

On the included 15-instrument educational market sample, the answer is **no**.
That negative result is the project's main evidence: the pipeline detects that
a validation-period signal does not survive the frozen test period.

## Frozen out-of-sample result

| Metric | Top-3 model portfolio | Equal-weight benchmark |
|---|---:|---:|
| Test total return | -9.41% | -1.37% |
| Annualized Sharpe | -1.33 | -0.24 |
| Maximum drawdown | -16.19% | -6.61% |
| Total modeled cost | 1.82% | 0.21% |

- Validation selected Ridge over Random Forest and histogram gradient boosting.
- Test Rank IC: **-0.060** over 85 cross-sections.
- Three complete expanding walk-forward folds are reported; incomplete trailing
  windows are rejected rather than treated as evidence.
- Increasing slippage from 0 to 10 bps monotonically worsens every Top-N result.

These numbers come from [`results/baseline/metrics.json`](results/baseline/metrics.json)
and can be regenerated with the command below. They are a small educational
sample result, not evidence about the full CSI 300 and not investment advice.

![Out-of-sample equity](results/baseline/equity.svg)

## Reproduce

Requires Git and [uv](https://docs.astral.sh/uv/).

```powershell
uv python install 3.11
uv sync --locked --group dev
uv run ruff format --check src tests scripts
uv run ruff check .
uv run mypy
uv run pytest --cov=ml_quant --cov-fail-under=85
uv run ml-quant validate --config configs/baseline.yaml
uv run ml-quant run --config configs/baseline.yaml --output results/reproduced
uv run ml-quant sensitivity --config configs/baseline.yaml --output results/sensitivity
```

The included CSV is sufficient for offline reproduction. To rebuild it from
the pinned upstream artifact:

```powershell
uv run --extra data python scripts/build_market_sample.py
```

## Research contract

```text
adjusted OHLCV + checksum
  → trailing factors observable at close t
  → purged chronological train / validation / test
  → validation-only model selection
  → score at close t
  → enter at open t+1
  → exit at open t+1+horizon
  → commission + sell stamp duty + two-sided slippage
  → model portfolio vs cost-matched equal weight and cash
```

The purge removes any training label whose exit reaches the validation period,
and likewise removes validation labels reaching the test period. Imputation and
scaling live inside the fitted scikit-learn pipeline and see training data only.

## Data and factors

The committed sample contains 15 Shanghai-listed instruments from 2018-01-02
through 2019-12-31, derived from a pinned Apache-2.0 dataset artifact. See the
complete provenance, hashes, field semantics, and caveats in
[`data/README.md`](data/README.md).

Factors are trailing 5/20/60-day momentum, 20/60-day volatility, 5/20-day
volume ratio, and intraday reversal. The project intentionally avoids claiming
value, quality, fundamentals, neutralization, or 50+ factors that are not
implemented.

## Artifacts

One run writes metrics and metadata JSON, predictions, daily IC, quantile
returns, holdings, portfolio and benchmark returns, expanding walk-forward
folds, and an SVG equity chart. Metadata records the Git SHA, configuration,
data SHA-256, Python, pandas, NumPy, and scikit-learn versions.

## Limitations

- The 15-stock sample is too small and short for an alpha claim.
- Upstream data does not establish point-in-time CSI 300 membership.
- Survivorship bias, delistings, ST status, suspensions, limit-up/down execution,
  lot size, T+1 sell constraints, market impact, and corporate-action audit data
  are not modeled.
- Costs are explicit first-order assumptions, not broker or order-book replay.
- Walk-forward folds reuse one model family chosen by the frozen validation
  protocol; they are robustness evidence, not independent strategy discovery.
- The archived prototypes under `legacy/` are intentionally not installed or
  presented as verified implementations.

## Repository map

```text
configs/                 frozen market and synthetic configurations
data/                    sample plus data card
src/ml_quant/            verified package and CLI
tests/                   leakage, execution, metric, data, and smoke tests
results/baseline/        canonical reproducible evidence
scripts/                 pinned data rebuild
legacy/                  unverified historical scaffold
PROGRESS.md              phase-by-phase verification record
AUDIT_EVIDENCE.md        audit commands and artifact mapping
```

Code is MIT licensed. The market sample retains its separately documented
upstream license and attribution.

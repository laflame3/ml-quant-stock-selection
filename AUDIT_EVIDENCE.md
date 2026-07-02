# Audit evidence

## Scope

- Original audit baseline: `e09d005e1ea82c09a413644dd9ebe075a4c752ea`
- Implementation branch: `feature/ml-quant-portfolio-v2`
- Reproducible code commit recorded by canonical run:
  `e54b93b17674b0104860eb0ff8a890c7bc3b19ad`
- Verification date: 2026-07-02

## Reproduction commands

```powershell
uv sync --locked --group dev
uv run ruff format --check src tests scripts
uv run ruff check .
uv run mypy
uv run pytest --cov=ml_quant --cov-report=term-missing --cov-fail-under=85
uv run ml-quant validate --config configs/baseline.yaml
uv run ml-quant run --config configs/baseline.yaml --output results/reproduced
uv run ml-quant sensitivity --config configs/baseline.yaml --output results/sensitivity
uv run --extra data python scripts/build_market_sample.py
```

Observed local review: 21 tests passed, 95.29% package coverage, Ruff and mypy
passed, the market sample validated as 7,305 rows / 15 assets, and rebuilding
the sample produced no Git diff.

A fresh local clone of commit `363e118e7fc0ee0f6790a8e9020a67a54ef5b4e1`
then passed the locked install, formatting, lint, typing, coverage, validation,
market smoke run, and final clean-tree assertion.

Remote GitHub Actions run
[`28570515480`](https://github.com/laflame3/ml-quant-stock-selection/actions/runs/28570515480)
passed the same gates on Ubuntu and Windows. The preceding run caught a genuine
CRLF/LF checksum mismatch; the fix canonicalizes tabular newlines before hashing
and adds a regression test rather than weakening checksum enforcement.

## Claim-to-artifact map

| Claim | Evidence |
|---|---|
| Data source and license are disclosed | `data/README.md` |
| Data/config are pinned | `configs/baseline.yaml`, data SHA-256, `uv.lock` |
| Labels do not cross split boundaries | `src/ml_quant/split.py`, `tests/test_split.py` |
| Signal cannot trade at the observed close | `src/ml_quant/factors.py`, execution test |
| Preprocessing fits training data only | sklearn pipeline and preprocessing test |
| Test did not select the model | validation scores and selected model in `metrics.json` |
| Costs include commission, stamp duty, and slippage | config, cost tests, return artifacts |
| Results are not cherry-picked positive claims | negative frozen result in README and metrics |
| Robustness is evaluated | `walk_forward.csv`, `results/sensitivity/sensitivity.csv` |
| Results identify their code and environment | `results/baseline/metadata.json` |

## Canonical result

The selected Ridge model has test Rank IC -0.0601 and cost-after Top-3 return
-9.41%, versus -1.37% for the cost-matched equal-weight benchmark. Three
complete expanding folds have mean Rank IC 0.0171. This is evidence that the
simple factors fail on this sample, not evidence of alpha.

## Known limitations

Point-in-time membership, survivorship, suspensions, price limits, T+1 sale
constraints, lot sizing, and market impact remain outside the sample's evidence
boundary and are disclosed in the README.

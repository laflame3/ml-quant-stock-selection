# Audit evidence

## Baseline

- Branch baseline: `main`
- Baseline commit: `c45aa2b9c4ab5144994e942e89ee88aa58601526`
- Audit date: 2026-07-01

## P0 verification

```powershell
uv sync --locked --group dev
uv run ruff check .
uv run pytest -q
uv run ml-quant validate --config configs/baseline.yaml
uv run ml-quant run --config configs/baseline.yaml --output results/smoke
```

The included baseline uses deterministic synthetic data exclusively. Its metrics verify the
pipeline and are not evidence of investment performance. Market-data provenance and a genuine
out-of-sample experiment remain required before publishing research results.

P1 adds validation-only model selection, daily IC/Rank IC, an equal-weight benchmark, explicit
non-overlapping holding periods, and prediction artifacts. These remain synthetic software
evidence rather than market-performance evidence.

# Contributing

Use Python 3.11 and uv. Create a focused branch, update tests and documentation,
then run every command in the README reproduction block. Changes to time
semantics, costs, data, splits, or metrics must add a regression test and update
the canonical configuration. Never tune against the frozen test period.

Do not commit market data without documented source, redistribution terms,
schema, deterministic build steps, and SHA-256 checksums.

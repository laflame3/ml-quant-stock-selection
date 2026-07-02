from __future__ import annotations

import argparse
import json

from .config import load_config
from .data import load_market_panel, make_synthetic_panel, validate_panel
from .research import run_baseline, run_sensitivity


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Leakage-aware stock-selection research baseline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate", help="validate the deterministic sample panel")
    validate.add_argument("--config", required=True)
    run = subparsers.add_parser("run", help="run the deterministic baseline")
    run.add_argument("--config", required=True)
    run.add_argument("--output", required=True)
    sensitivity = subparsers.add_parser("sensitivity", help="run cost and Top-N sensitivity")
    sensitivity.add_argument("--config", required=True)
    sensitivity.add_argument("--output", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    if args.command == "validate":
        panel = (
            validate_panel(make_synthetic_panel(config.periods, config.assets, config.seed))
            if config.data_kind == "synthetic"
            else load_market_panel(config.data_path, config.data_sha256)
        )
        print(
            json.dumps(
                {
                    "rows": len(panel),
                    "assets": panel["asset"].nunique(),
                    "start": str(panel["date"].min().date()),
                    "end": str(panel["date"].max().date()),
                    "data_kind": config.data_kind,
                }
            )
        )
        return
    if args.command == "sensitivity":
        result = run_sensitivity(config, args.output)
        print(result.to_json(orient="records"))
        return
    metrics = run_baseline(config, args.output)
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()

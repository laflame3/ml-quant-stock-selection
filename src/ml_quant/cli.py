from __future__ import annotations

import argparse
import json

from .config import load_config
from .data import make_synthetic_panel, validate_panel
from .research import run_baseline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Leakage-aware stock-selection research baseline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate", help="validate the deterministic sample panel")
    validate.add_argument("--config", required=True)
    run = subparsers.add_parser("run", help="run the deterministic baseline")
    run.add_argument("--config", required=True)
    run.add_argument("--output", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    if args.command == "validate":
        panel = validate_panel(make_synthetic_panel(config.periods, config.assets, config.seed))
        print(json.dumps({"rows": len(panel), "assets": panel["asset"].nunique()}))
        return
    metrics = run_baseline(config, args.output)
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()

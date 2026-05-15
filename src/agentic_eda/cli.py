from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .pipeline import run_agentic_eda


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Agentic EDA pipeline.")
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to input CSV dataset.",
    )
    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/latest",
        help="Directory where outputs are saved.",
    )
    parser.add_argument(
        "--provider",
        choices=["ollama", "openai", "gemini"],
        help="Optional provider override (replaces config provider.name).",
    )
    parser.add_argument(
        "--model",
        help="Optional model override (replaces config provider.model).",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    config = load_config(args.config)
    if args.provider:
        config.provider.name = args.provider
    if args.model:
        config.provider.model = args.model

    result = run_agentic_eda(
        dataset_path=Path(args.dataset),
        output_dir=Path(args.output_dir),
        config=config,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml

from rbsa.config import load_config
from rbsa.models.base import StyleResult
from rbsa.pipeline import RunResult, run_pipeline
from rbsa.reporting import save_run

DEFAULT_RESULTS_DIR: Path = Path("results")


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the analysis from the command line and return the exit code."""
    options: argparse.Namespace = _build_parser().parse_args(args=arguments)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    try:
        result: RunResult = run_pipeline(config=load_config(path=options.config))
        run_dir: Path = save_run(
            result=result, config_path=options.config, results_dir=options.output
        )
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    for fund_name, fund in result.funds.items():
        print(_format_summary(fund_name=fund_name, result=fund.full_period))
    print(f"Results saved to {run_dir}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        prog="rbsa",
        description="Returns-based style analysis of equity funds.",
    )
    parser.add_argument("--config", type=Path, required=True, help="YAML file describing the run")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="folder for saved results (default: %(default)s)",
    )
    return parser


def _format_summary(fund_name: str, result: StyleResult) -> str:
    weights: str = ", ".join(f"{index} {weight:.2%}" for index, weight in result.weights.items())
    return (
        f"{fund_name}: {weights}, "
        f"selection return {result.selection_return:.2e} per day, R² {result.r_squared:.4f}"
    )

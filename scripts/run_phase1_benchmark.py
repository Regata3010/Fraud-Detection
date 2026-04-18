from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from drift.simulator import evaluate_drift_benchmarks
from features.data_access import load_ieee_cis_train, read_any_table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 1 drift benchmarks.")
    parser.add_argument("--input-path", type=Path, default=PROJECT_ROOT / "artifacts" / "train_merged.csv.gz")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument(
        "--output-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "phase1_benchmark" / "benchmark_table.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.input_path.exists():
        df = read_any_table(args.input_path)
    else:
        df = load_ieee_cis_train(args.data_dir)
    benchmark = evaluate_drift_benchmarks(df)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    benchmark.to_csv(args.output_path, index=False)
    benchmark.to_json(args.output_path.with_suffix(".json"), orient="records", indent=2)
    print(f"Benchmark table written to: {args.output_path}")
    print(benchmark.to_string(index=False))


if __name__ == "__main__":
    main()

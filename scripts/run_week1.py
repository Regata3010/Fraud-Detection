from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all Week 1 local pipeline steps.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Directory containing train_transaction.csv and train_identity.csv",
    )
    parser.add_argument(
        "--skip-eda-plots",
        action="store_true",
        help="Skip matplotlib plot generation in EDA step.",
    )
    parser.add_argument(
        "--stop-after",
        choices=["ingest", "eda", "baseline", "drift"],
        default=None,
        help="Stop pipeline after a specific step.",
    )
    return parser.parse_args()


def _run(cmd: list[str]) -> None:
    subprocess.check_call(cmd, cwd=PROJECT_ROOT)


def main() -> None:
    args = parse_args()
    python = sys.executable

    _run([python, "scripts/ingest_data.py", "--data-dir", str(args.data_dir)])
    if args.stop_after == "ingest":
        return

    eda_cmd = [python, "scripts/run_eda.py"]
    if args.skip_eda_plots:
        eda_cmd.append("--no-plots")
    _run(eda_cmd)
    if args.stop_after == "eda":
        return

    _run([python, "scripts/train_baseline.py"])
    if args.stop_after == "baseline":
        return

    _run([python, "scripts/run_drift_experiments.py"])


if __name__ == "__main__":
    main()

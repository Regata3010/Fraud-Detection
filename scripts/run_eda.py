from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fraud_week1.eda import generate_eda_report
from fraud_week1.io_utils import load_ieee_cis_train, read_tabular


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run script-based EDA for IEEE-CIS data.")
    parser.add_argument(
        "--input-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "train_merged.csv.gz",
        help="Merged dataset path. If absent, raw files from --data-dir are loaded.",
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "eda"
    )
    parser.add_argument("--target-col", type=str, default="isFraud")
    parser.add_argument("--top-n-numeric", type=int, default=20)
    parser.add_argument("--top-n-missing", type=int, default=30)
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.input_path.exists():
        df = read_tabular(args.input_path)
    else:
        df = load_ieee_cis_train(args.data_dir)

    report = generate_eda_report(
        df=df,
        output_dir=args.output_dir,
        target_col=args.target_col,
        top_n_numeric=args.top_n_numeric,
        top_n_missing=args.top_n_missing,
        make_plots=not args.no_plots,
    )
    print(f"EDA report written to: {args.output_dir / 'eda_report.json'}")
    print(
        "Class imbalance (positive rate): "
        f"{report['class_imbalance']['positive_rate']:.6f}"
    )


if __name__ == "__main__":
    main()

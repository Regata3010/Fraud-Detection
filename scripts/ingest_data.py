from __future__ import annotations

import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

import sys

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fraud_week1.io_utils import load_ieee_cis_train, summarize_dataframe, write_json, write_tabular


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load/merge IEEE-CIS train files and save local merged dataset."
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument(
        "--output-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "train_merged.csv.gz",
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "data_summary.json",
    )
    parser.add_argument(
        "--dictionary-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "data_dictionary.csv",
    )
    parser.add_argument("--nrows-transaction", type=int, default=None)
    parser.add_argument("--nrows-identity", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_ieee_cis_train(
        data_dir=args.data_dir,
        nrows_transaction=args.nrows_transaction,
        nrows_identity=args.nrows_identity,
    )
    write_tabular(df, args.output_path)
    summary = summarize_dataframe(df)
    write_json(summary, args.summary_path)
    dictionary = (
        df.dtypes.rename("dtype")
        .to_frame()
        .assign(
            missing_pct=(df.isna().mean() * 100.0).round(4),
            nunique=df.nunique(dropna=True),
        )
        .reset_index(names="column")
    )
    args.dictionary_path.parent.mkdir(parents=True, exist_ok=True)
    dictionary.to_csv(args.dictionary_path, index=False)
    print(f"Merged dataset written to: {args.output_path}")
    print(f"Summary written to: {args.summary_path}")
    print(f"Data dictionary written to: {args.dictionary_path}")
    print(f"Rows={summary['rows']}, Columns={summary['columns']}")


if __name__ == "__main__":
    main()

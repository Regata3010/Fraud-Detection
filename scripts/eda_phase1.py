from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features.data_access import load_ieee_cis_train, read_any_table, write_any_table
from features.selection import top_correlated_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 1 EDA (.py-only).")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Directory containing train_transaction.csv and train_identity.csv",
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "train_merged.csv.gz",
        help="Use existing merged dataset if present.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "eda_phase1",
    )
    parser.add_argument("--target-col", type=str, default="isFraud")
    parser.add_argument("--top-n-correlations", type=int, default=30)
    parser.add_argument("--top-n-missing", type=int, default=40)
    parser.add_argument("--top-n-distributions", type=int, default=8)
    parser.add_argument("--sample-rows", type=int, default=150000)
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def _load_dataset(args: argparse.Namespace) -> pd.DataFrame:
    if args.input_path.exists():
        df = read_any_table(args.input_path)
    else:
        df = load_ieee_cis_train(args.data_dir)
        write_any_table(df, args.input_path)

    if args.sample_rows and len(df) > args.sample_rows:
        df = df.sample(n=args.sample_rows, random_state=42)
    return df.reset_index(drop=True)


def _plot_class_imbalance(df: pd.DataFrame, target_col: str, output_dir: Path) -> None:
    counts = df[target_col].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["Non-Fraud", "Fraud"], [counts.get(0, 0), counts.get(1, 0)])
    ax.set_title("Class imbalance")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(output_dir / "class_imbalance.png", dpi=150)
    plt.close(fig)


def _plot_feature_distributions(
    df: pd.DataFrame,
    target_col: str,
    features: list[str],
    output_dir: Path,
) -> None:
    for feature in features:
        fraud_values = df.loc[df[target_col] == 1, feature].dropna()
        non_fraud_values = df.loc[df[target_col] == 0, feature].dropna()
        if fraud_values.empty or non_fraud_values.empty:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(non_fraud_values, bins=50, density=True, alpha=0.5, label="Non-Fraud")
        ax.hist(fraud_values, bins=50, density=True, alpha=0.5, label="Fraud")
        ax.set_title(f"Distribution by class: {feature}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"dist_{feature}.png", dpi=150)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = _load_dataset(args)

    if args.target_col not in df.columns:
        raise KeyError(f"Missing target column '{args.target_col}' in dataset.")

    class_rate = float(df[args.target_col].mean())
    missing_pct = (df.isna().mean() * 100.0).sort_values(ascending=False)
    corr_df = top_correlated_features(
        df=df,
        target_col=args.target_col,
        top_n=args.top_n_correlations,
    )
    corr_df.to_csv(args.output_dir / "top_correlated_features.csv", index=False)

    report = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "target_col": args.target_col,
        "fraud_rate": round(class_rate, 6),
        "fraud_count": int(df[args.target_col].sum()),
        "non_fraud_count": int((1 - df[args.target_col]).sum()),
        "top_missing_pct": {
            col: round(float(value), 4)
            for col, value in missing_pct.head(args.top_n_missing).items()
        },
        "top_correlated_features": corr_df.head(10).to_dict(orient="records"),
    }
    (args.output_dir / "eda_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    missing_pct.to_csv(args.output_dir / "missingness_pct.csv", header=["missing_pct"])

    if not args.no_plots:
        _plot_class_imbalance(df, args.target_col, args.output_dir)
        numeric_candidates = [
            col
            for col in corr_df["feature"].tolist()
            if pd.api.types.is_numeric_dtype(df[col])
        ][: args.top_n_distributions]
        _plot_feature_distributions(
            df=df,
            target_col=args.target_col,
            features=numeric_candidates,
            output_dir=args.output_dir,
        )

    print(f"EDA artifacts saved to: {args.output_dir}")
    print(f"Fraud rate: {class_rate:.6f}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features.data_access import load_ieee_cis_train, read_any_table
from models.train import chronological_split, save_artifacts, train_local_ensemble


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Phase 1 local ensemble.")
    parser.add_argument("--input-path", type=Path, default=PROJECT_ROOT / "artifacts" / "train_merged.csv.gz")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "phase1_models")
    parser.add_argument("--target-col", type=str, default="isFraud")
    parser.add_argument("--time-col", type=str, default="TransactionDT")
    parser.add_argument("--target-auc", type=float, default=0.93)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.input_path.exists():
        df = read_any_table(args.input_path)
    else:
        df = load_ieee_cis_train(args.data_dir)

    train_df, val_df, _ = chronological_split(
        df=df,
        target_col=args.target_col,
        time_col=args.time_col,
    )
    artifacts = train_local_ensemble(train_df=train_df, val_df=val_df, target_col=args.target_col)
    save_artifacts(artifacts, args.output_dir)

    metrics = artifacts["metrics"]
    
    # Log metrics to MLflow for visibility in Azure ML UI
    try:
        import mlflow
        mlflow.log_metric("auc", metrics["auc"])
        mlflow.log_metric("recall", metrics["recall"])
        mlflow.log_metric("fpr", metrics["fpr"])
        print("Successfully logged metrics to MLflow.")
    except Exception as e:
        print(f"Could not log to MLflow: {e}")

    status = "met" if metrics["auc"] >= args.target_auc else "below"
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Validation AUC: {metrics['auc']:.6f}")
    print(f"Target AUC ({args.target_auc:.2f}) {status} target.")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()

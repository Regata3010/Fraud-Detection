from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fraud_week1.io_utils import load_ieee_cis_train, read_tabular
from fraud_week1.modeling import (
    load_training_config,
    save_training_artifacts,
    train_baseline_xgboost,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train local baseline XGBoost model.")
    parser.add_argument(
        "--input-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "train_merged.csv.gz",
        help="Merged dataset path. If absent, raw files from --data-dir are loaded.",
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument(
        "--config-path",
        type=Path,
        default=PROJECT_ROOT / "configs" / "baseline_config.json",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "models"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_training_config(args.config_path)

    if args.input_path.exists():
        df = read_tabular(args.input_path)
    else:
        df = load_ieee_cis_train(args.data_dir)

    model, feature_engineer, metrics = train_baseline_xgboost(
        df=df,
        target_col=config["target_col"],
        random_state=config["random_state"],
        test_size=config["test_size"],
        xgb_params=config["xgb_params"],
    )
    save_training_artifacts(
        model=model,
        feature_engineer=feature_engineer,
        metrics=metrics,
        output_dir=args.output_dir,
    )

    target_auc = float(config["target_auc"])
    achieved_auc = float(metrics["validation_auc"])
    status = "met" if achieved_auc >= target_auc else "below"
    print(f"Validation ROC-AUC: {achieved_auc:.6f}")
    print(f"Target ROC-AUC ({target_auc:.2f}) {status} target.")
    print(f"Metrics saved to: {args.output_dir / 'metrics.json'}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

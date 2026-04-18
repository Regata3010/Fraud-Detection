from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features.data_access import load_ieee_cis_train, read_any_table
from features.engineering import FraudFeatureEngineer
from models.evaluate import compute_binary_metrics


def chronological_split(
    df: pd.DataFrame,
    target_col: str = "isFraud",
    time_col: str = "TransactionDT",
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if target_col not in df.columns:
        raise KeyError(f"Missing target column: {target_col}")
    if time_col not in df.columns:
        raise KeyError(f"Missing time column required for chronological split: {time_col}")

    ordered = df.sort_values(time_col).reset_index(drop=True)
    n_rows = len(ordered)
    train_end = int(n_rows * train_ratio)
    val_end = int(n_rows * (train_ratio + val_ratio))
    train_df = ordered.iloc[:train_end].copy()
    val_df = ordered.iloc[train_end:val_end].copy()
    test_df = ordered.iloc[val_end:].copy()
    return train_df, val_df, test_df


def train_local_ensemble(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: str = "isFraud",
    blend_weights: tuple[float, float] = (0.6, 0.4),
    xgb_params: dict[str, Any] | None = None,
    nn_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if target_col not in train_df.columns or target_col not in val_df.columns:
        raise KeyError(f"Target column '{target_col}' missing from train/validation data.")
    if not np.isclose(sum(blend_weights), 1.0):
        raise ValueError("blend_weights must sum to 1.0")

    default_xgb_params = {
        "n_estimators": 600,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.8,
        "scale_pos_weight": 29,
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": -1,
    }
    if xgb_params:
        default_xgb_params.update(xgb_params)

    default_nn_params = {
        "hidden_layer_sizes": (128, 64),
        "activation": "relu",
        "solver": "adam",
        "alpha": 1e-4,
        "learning_rate_init": 1e-3,
        "batch_size": 1024,
        "max_iter": 30,
        "random_state": 42,
    }
    if nn_params:
        default_nn_params.update(nn_params)

    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError(
            "xgboost is required for local training. Install requirements first."
        ) from exc

    engineer = FraudFeatureEngineer()
    X_train = engineer.fit_transform(train_df.drop(columns=[target_col]), train_df[target_col])
    X_val = engineer.transform(val_df.drop(columns=[target_col]))
    y_train = train_df[target_col].astype(int).to_numpy()
    y_val = val_df[target_col].astype(int).to_numpy()

    xgb_model = XGBClassifier(**default_xgb_params)
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    xgb_scores = xgb_model.predict_proba(X_val)[:, 1]

    nn_model = MLPClassifier(**default_nn_params)
    nn_model.fit(X_train, y_train)
    nn_scores = nn_model.predict_proba(X_val)[:, 1]

    blended = (blend_weights[0] * xgb_scores) + (blend_weights[1] * nn_scores)
    metrics = compute_binary_metrics(y_true=y_val, y_score=blended, threshold=0.5)
    metrics["xgb_auc"] = float(compute_binary_metrics(y_true=y_val, y_score=xgb_scores)["auc"])
    metrics["nn_auc"] = float(compute_binary_metrics(y_true=y_val, y_score=nn_scores)["auc"])

    return {
        "feature_engineer": engineer,
        "xgb_model": xgb_model,
        "nn_model": nn_model,
        "blend_weights": blend_weights,
        "metrics": metrics,
    }


def save_artifacts(artifacts: dict[str, Any], output_dir: Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, output_dir / "ensemble.joblib")
    (output_dir / "metrics.json").write_text(
        json.dumps(artifacts["metrics"], indent=2), encoding="utf-8"
    )


def _load_dataset(args: argparse.Namespace) -> pd.DataFrame:
    if args.input_path and Path(args.input_path).exists():
        return read_any_table(Path(args.input_path))
    if args.data_dir:
        return load_ieee_cis_train(Path(args.data_dir))
    raise ValueError("Either --input-path (existing file) or --data-dir must be provided.")


def run_local_training(args: argparse.Namespace) -> None:
    df = _load_dataset(args)
    train_df, val_df, _ = chronological_split(df, target_col=args.target_col, time_col=args.time_col)
    artifacts = train_local_ensemble(train_df=train_df, val_df=val_df, target_col=args.target_col)
    save_artifacts(artifacts, Path(args.output_dir))
    target_auc = float(args.target_auc)
    achieved = artifacts["metrics"]["auc"]
    status = "met" if achieved >= target_auc else "below"
    print(f"Validation AUC: {achieved:.6f}")
    print(f"Target AUC {target_auc:.2f} is {status} target.")


def run_sagemaker_training(args: argparse.Namespace) -> None:
    train_channel = Path(os.environ.get("SM_CHANNEL_TRAIN", args.train_channel or ""))
    val_channel = Path(os.environ.get("SM_CHANNEL_VALIDATION", args.validation_channel or ""))
    model_dir = Path(os.environ.get("SM_MODEL_DIR", args.output_dir))

    if not train_channel.exists() or not val_channel.exists():
        raise FileNotFoundError("SageMaker channels not found. Check SM_CHANNEL_* paths.")

    train_path = next(train_channel.glob("*.parquet"), None) or next(train_channel.glob("*.csv"), None)
    val_path = next(val_channel.glob("*.parquet"), None) or next(val_channel.glob("*.csv"), None)
    if train_path is None or val_path is None:
        raise FileNotFoundError("No train/validation files found in SageMaker channels.")

    train_df = read_any_table(train_path)
    val_df = read_any_table(val_path)
    artifacts = train_local_ensemble(train_df=train_df, val_df=val_df, target_col=args.target_col)
    save_artifacts(artifacts, model_dir)
    print(f"Saved SageMaker model artifacts to {model_dir}")


def model_fn(model_dir: str) -> dict[str, Any]:
    model_path = Path(model_dir) / "ensemble.joblib"
    return joblib.load(model_path)


def input_fn(request_body: str, request_content_type: str) -> pd.DataFrame:
    if request_content_type == "application/json":
        payload = json.loads(request_body)
        return pd.DataFrame(payload if isinstance(payload, list) else [payload])
    raise ValueError(f"Unsupported content type: {request_content_type}")


def predict_fn(input_data: pd.DataFrame, model: dict[str, Any]) -> np.ndarray:
    engineer = model["feature_engineer"]
    xgb_model = model["xgb_model"]
    nn_model = model["nn_model"]
    weights = model.get("blend_weights", (0.6, 0.4))
    features = engineer.transform(input_data)
    xgb_scores = xgb_model.predict_proba(features)[:, 1]
    nn_scores = nn_model.predict_proba(features)[:, 1]
    return (weights[0] * xgb_scores) + (weights[1] * nn_scores)


def output_fn(prediction: np.ndarray, accept: str) -> str:
    if accept != "application/json":
        raise ValueError(f"Unsupported accept type: {accept}")
    return json.dumps({"scores": prediction.tolist()})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training entry point.")
    parser.add_argument("--mode", choices=["local", "sagemaker"], default="local")
    parser.add_argument("--input-path", type=Path, default=PROJECT_ROOT / "artifacts" / "train_merged.csv.gz")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "models")
    parser.add_argument("--target-col", type=str, default="isFraud")
    parser.add_argument("--time-col", type=str, default="TransactionDT")
    parser.add_argument("--target-auc", type=float, default=0.93)
    parser.add_argument("--train-channel", type=Path, default=None)
    parser.add_argument("--validation-channel", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "local":
        run_local_training(args)
    else:
        run_sagemaker_training(args)


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .feature_engineering import FraudFeatureEngineer


def load_training_config(config_path: Path) -> dict[str, Any]:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Training config not found: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def train_baseline_xgboost(
    df: pd.DataFrame,
    target_col: str,
    random_state: int,
    test_size: float,
    xgb_params: dict[str, Any],
) -> tuple[Any, FraudFeatureEngineer, dict[str, float]]:
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError(
            "xgboost is not installed. Install dependencies from requirements.txt first."
        ) from exc

    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' does not exist in the dataframe.")

    y = df[target_col].astype(int)
    X = df.drop(columns=[target_col])

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    engineer = FraudFeatureEngineer()
    X_train_fe = engineer.fit_transform(X_train, y_train)
    X_val_fe = engineer.transform(X_val)

    model = XGBClassifier(**xgb_params)
    model.fit(X_train_fe, y_train, eval_set=[(X_val_fe, y_val)], verbose=False)
    val_pred = model.predict_proba(X_val_fe)[:, 1]
    val_auc = float(roc_auc_score(y_val, val_pred))

    metrics = {
        "validation_auc": val_auc,
        "train_rows": float(X_train_fe.shape[0]),
        "validation_rows": float(X_val_fe.shape[0]),
        "n_features": float(X_train_fe.shape[1]),
    }
    return model, engineer, metrics


def save_training_artifacts(
    model: Any,
    feature_engineer: FraudFeatureEngineer,
    metrics: dict[str, float],
    output_dir: Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if hasattr(model, "save_model"):
        model.save_model(str(output_dir / "baseline_xgboost.json"))
    else:
        joblib.dump(model, output_dir / "baseline_xgboost.joblib")

    joblib.dump(feature_engineer, output_dir / "feature_engineer.joblib")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

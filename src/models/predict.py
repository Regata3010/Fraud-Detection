from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


def load_artifacts(model_dir: Path) -> dict[str, Any]:
    model_dir = Path(model_dir)
    artifact_path = model_dir / "ensemble.joblib"
    if not artifact_path.exists():
        raise FileNotFoundError(f"Missing model artifact: {artifact_path}")
    return joblib.load(artifact_path)


def predict_scores(payload_df: pd.DataFrame, artifacts: dict[str, Any]) -> np.ndarray:
    engineer = artifacts["feature_engineer"]
    xgb_model = artifacts["xgb_model"]
    nn_model = artifacts["nn_model"]
    weights = artifacts.get("blend_weights", (0.6, 0.4))

    features = engineer.transform(payload_df)
    xgb_scores = xgb_model.predict_proba(features)[:, 1]
    nn_scores = nn_model.predict_proba(features)[:, 1]
    scores = (weights[0] * xgb_scores) + (weights[1] * nn_scores)
    return np.asarray(scores, dtype=float)

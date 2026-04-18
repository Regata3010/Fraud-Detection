from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from drift.detector import DriftDetector
from models.evaluate import compute_binary_metrics
from models.train import chronological_split, train_local_ensemble


def simulate_drift(df: pd.DataFrame, shift_type: str, random_state: int = 42) -> pd.DataFrame:
    shifted = df.copy()
    rng = np.random.default_rng(random_state)
    fraud_mask = shifted["isFraud"] == 1 if "isFraud" in shifted.columns else pd.Series(True, index=shifted.index)

    if shift_type == "amount":
        if "TransactionAmt" in shifted.columns:
            shifted.loc[fraud_mask, "TransactionAmt"] = (
                shifted.loc[fraud_mask, "TransactionAmt"].fillna(0) * 0.3
            )
    elif shift_type == "time":
        if "TransactionDT" in shifted.columns:
            hours = rng.integers(9, 17, size=int(fraud_mask.sum()))
            existing_days = (
                shifted.loc[fraud_mask, "TransactionDT"].fillna(0).astype(int) // 86400
            )
            shifted.loc[fraud_mask, "TransactionDT"] = (existing_days * 86400) + (hours * 3600)
    elif shift_type == "merchant":
        if "ProductCD" in shifted.columns:
            shifted.loc[fraud_mask, "ProductCD"] = "W"
    else:
        raise ValueError("shift_type must be one of: amount, time, merchant")

    return shifted


def evaluate_drift_benchmarks(
    df: pd.DataFrame,
    target_col: str = "isFraud",
    time_col: str = "TransactionDT",
) -> pd.DataFrame:
    train_df, val_df, test_df = chronological_split(df, target_col=target_col, time_col=time_col)
    artifacts = train_local_ensemble(train_df=train_df, val_df=val_df, target_col=target_col)

    engineer = artifacts["feature_engineer"]
    xgb_model = artifacts["xgb_model"]
    nn_model = artifacts["nn_model"]
    weights = artifacts["blend_weights"]

    def score(frame: pd.DataFrame) -> np.ndarray:
        features = engineer.transform(frame.drop(columns=[target_col]))
        xgb_scores = xgb_model.predict_proba(features)[:, 1]
        nn_scores = nn_model.predict_proba(features)[:, 1]
        return (weights[0] * xgb_scores) + (weights[1] * nn_scores)

    baseline_scores = score(test_df)
    baseline_metrics = compute_binary_metrics(
        y_true=test_df[target_col].to_numpy(),
        y_score=baseline_scores,
    )

    reference_features = engineer.transform(val_df.drop(columns=[target_col]))
    detector = DriftDetector().fit(reference_features)

    rows = [
        {
            "scenario": "Baseline no drift",
            "auc": baseline_metrics["auc"],
            "recall": baseline_metrics["recall"],
            "fpr": baseline_metrics["fpr"],
            "drift_psi": 0.0,
            "recovery": "—",
        }
    ]

    for shift in ("amount", "time", "merchant"):
        shifted_test = simulate_drift(test_df, shift_type=shift)
        shifted_scores = score(shifted_test)
        shifted_metrics = compute_binary_metrics(
            y_true=shifted_test[target_col].to_numpy(),
            y_score=shifted_scores,
        )
        shifted_features = engineer.transform(shifted_test.drop(columns=[target_col]))
        drift_scores = detector.score(shifted_features)
        rows.append(
            {
                "scenario": f"{shift.title()} shift no adapt",
                "auc": shifted_metrics["auc"],
                "recall": shifted_metrics["recall"],
                "fpr": shifted_metrics["fpr"],
                "drift_psi": float(drift_scores["psi"].max()),
                "recovery": "—",
            }
        )

    # Local recovery proxy: retrain on train+val and evaluate shifted amount test.
    retrain_frame = pd.concat([train_df, val_df], ignore_index=True).sort_values(time_col)
    retrain_train, retrain_val, _ = chronological_split(
        retrain_frame, target_col=target_col, time_col=time_col
    )
    retrained = train_local_ensemble(
        train_df=retrain_train, val_df=retrain_val, target_col=target_col
    )
    engineer_r = retrained["feature_engineer"]
    xgb_r = retrained["xgb_model"]
    nn_r = retrained["nn_model"]
    weights_r = retrained["blend_weights"]
    amount_shifted = simulate_drift(test_df, shift_type="amount")
    features_r = engineer_r.transform(amount_shifted.drop(columns=[target_col]))
    scores_r = (weights_r[0] * xgb_r.predict_proba(features_r)[:, 1]) + (
        weights_r[1] * nn_r.predict_proba(features_r)[:, 1]
    )
    metrics_r = compute_binary_metrics(amount_shifted[target_col].to_numpy(), scores_r)
    drift_r = DriftDetector().fit(engineer_r.transform(retrain_val.drop(columns=[target_col]))).score(
        features_r
    )
    rows.append(
        {
            "scenario": "Amount shift with adapt",
            "auc": metrics_r["auc"],
            "recall": metrics_r["recall"],
            "fpr": metrics_r["fpr"],
            "drift_psi": float(drift_r["psi"].max()),
            "recovery": "local retrain",
        }
    )
    return pd.DataFrame(rows)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run local drift benchmark scenarios.")
    parser.add_argument("--input-path", type=Path, default=PROJECT_ROOT / "artifacts" / "train_merged.csv.gz")
    parser.add_argument("--output-path", type=Path, default=PROJECT_ROOT / "artifacts" / "phase1_benchmark" / "benchmark_table.csv")
    parser.add_argument("--output-json", type=Path, default=PROJECT_ROOT / "artifacts" / "phase1_benchmark" / "benchmark_table.json")
    args = parser.parse_args()

    if not args.input_path.exists():
        raise FileNotFoundError(f"Missing merged dataset: {args.input_path}")
    df = pd.read_csv(args.input_path)
    benchmark = evaluate_drift_benchmarks(df)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    benchmark.to_csv(args.output_path, index=False)
    args.output_json.write_text(benchmark.to_json(orient="records", indent=2), encoding="utf-8")
    print(f"Benchmark table written to: {args.output_path}")
    print(json.dumps(benchmark.to_dict(orient="records"), indent=2))


if __name__ == "__main__":
    main()

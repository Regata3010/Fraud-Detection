from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _numeric_features(df: pd.DataFrame, target_col: str, top_n: int) -> list[str]:
    numeric = [
        col
        for col in df.select_dtypes(include=[np.number]).columns
        if col not in {target_col, "TransactionID"}
    ]
    if not numeric:
        return []
    ranked = df[numeric].var(numeric_only=True).sort_values(ascending=False)
    return ranked.head(top_n).index.tolist()


def _build_numeric_distribution_summary(
    df: pd.DataFrame, target_col: str, features: list[str]
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for feature in features:
        grouped = df[[feature, target_col]].dropna().groupby(target_col)[feature]
        for cls, values in grouped:
            quantiles = values.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).to_dict()
            records.append(
                {
                    "feature": feature,
                    "class": int(cls),
                    "count": int(values.shape[0]),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=0)),
                    "q10": float(quantiles.get(0.1, np.nan)),
                    "q25": float(quantiles.get(0.25, np.nan)),
                    "q50": float(quantiles.get(0.5, np.nan)),
                    "q75": float(quantiles.get(0.75, np.nan)),
                    "q90": float(quantiles.get(0.9, np.nan)),
                }
            )
    return pd.DataFrame.from_records(records)


def _suspicious_leakage_columns(df: pd.DataFrame, target_col: str) -> list[str]:
    candidates = []
    for col in df.columns:
        lowered = col.lower()
        if col == target_col:
            continue
        if "target" in lowered or ("fraud" in lowered and lowered != "isfraud"):
            candidates.append(col)
    return sorted(candidates)


def generate_eda_report(
    df: pd.DataFrame,
    output_dir: Path,
    target_col: str = "isFraud",
    top_n_numeric: int = 20,
    top_n_missing: int = 30,
    make_plots: bool = True,
) -> dict[str, Any]:
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not present in dataframe.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    target = df[target_col].astype(float)
    class_counts = target.value_counts(dropna=False).sort_index()
    imbalance = {
        "positive_rate": round(float(target.mean()), 6),
        "positive_count": int(class_counts.get(1.0, 0)),
        "negative_count": int(class_counts.get(0.0, 0)),
    }

    missing_pct = (df.isna().mean() * 100.0).sort_values(ascending=False)
    selected_numeric = _numeric_features(df, target_col=target_col, top_n=top_n_numeric)
    distributions = _build_numeric_distribution_summary(
        df=df,
        target_col=target_col,
        features=selected_numeric,
    )

    report: dict[str, Any] = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "class_imbalance": imbalance,
        "top_missing_pct": {
            col: round(float(value), 3)
            for col, value in missing_pct.head(top_n_missing).items()
        },
        "selected_numeric_features": selected_numeric,
        "possible_leakage_columns": _suspicious_leakage_columns(df, target_col=target_col),
    }

    report_path = output_dir / "eda_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    distributions.to_csv(output_dir / "numeric_distributions.csv", index=False)

    if make_plots:
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "matplotlib is required for plotting. Re-run with --no-plots to skip plots."
            ) from exc

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(["Non-Fraud", "Fraud"], [imbalance["negative_count"], imbalance["positive_count"]])
        ax.set_title("Class Imbalance")
        ax.set_ylabel("Count")
        fig.tight_layout()
        fig.savefig(output_dir / "class_imbalance.png", dpi=150)
        plt.close(fig)

        for feature in selected_numeric[:6]:
            fig, ax = plt.subplots(figsize=(6, 4))
            fraud = df.loc[df[target_col] == 1, feature].dropna()
            non_fraud = df.loc[df[target_col] == 0, feature].dropna()
            ax.hist(non_fraud, bins=50, alpha=0.5, density=True, label="Non-Fraud")
            ax.hist(fraud, bins=50, alpha=0.5, density=True, label="Fraud")
            ax.set_title(f"Distribution: {feature}")
            ax.legend()
            fig.tight_layout()
            fig.savefig(output_dir / f"dist_{feature}.png", dpi=150)
            plt.close(fig)

    return report

from __future__ import annotations

import numpy as np
import pandas as pd


def top_correlated_features(
    df: pd.DataFrame,
    target_col: str = "isFraud",
    top_n: int = 30,
) -> pd.DataFrame:
    if target_col not in df.columns:
        raise KeyError(f"Missing target column: {target_col}")
    numeric = df.select_dtypes(include=[np.number]).copy()
    if target_col not in numeric.columns:
        raise TypeError("Target column must be numeric for correlation analysis.")

    corr = numeric.corr(numeric_only=True)[target_col].drop(labels=[target_col], errors="ignore")
    corr = corr.dropna().sort_values(key=lambda values: values.abs(), ascending=False)
    top = corr.head(top_n)
    return pd.DataFrame(
        {"feature": top.index.tolist(), "correlation": top.values.astype(float)}
    )

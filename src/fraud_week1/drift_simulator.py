from __future__ import annotations

import numpy as np
import pandas as pd


def apply_mean_shift(
    df: pd.DataFrame,
    columns: list[str],
    shift_strength: float = 0.8,
) -> pd.DataFrame:
    shifted = df.copy()
    for col in columns:
        if col not in shifted.columns:
            continue
        std = shifted[col].std(skipna=True)
        if pd.isna(std) or std == 0:
            continue
        shifted[col] = shifted[col] + (shift_strength * std)
    return shifted


def apply_category_shift(
    df: pd.DataFrame,
    columns: list[str],
    majority_boost: float = 0.3,
    seed: int = 42,
) -> pd.DataFrame:
    shifted = df.copy()
    rng = np.random.default_rng(seed)
    for col in columns:
        if col not in shifted.columns:
            continue
        values = shifted[col].astype(str).fillna("__MISSING__")
        counts = values.value_counts()
        if counts.empty:
            continue
        top_category = counts.index[0]
        candidates = values[values != top_category].index.to_numpy()
        if candidates.size == 0:
            continue
        n_to_flip = max(1, int(candidates.size * majority_boost))
        chosen = rng.choice(candidates, size=min(n_to_flip, candidates.size), replace=False)
        shifted.loc[chosen, col] = top_category
    return shifted


def apply_missingness_shift(
    df: pd.DataFrame,
    columns: list[str],
    additional_missing_rate: float = 0.2,
    seed: int = 42,
) -> pd.DataFrame:
    shifted = df.copy()
    rng = np.random.default_rng(seed)
    for col in columns:
        if col not in shifted.columns:
            continue
        available = shifted[col].notna()
        available_idx = shifted.index[available].to_numpy()
        if available_idx.size == 0:
            continue
        n_to_null = max(1, int(available_idx.size * additional_missing_rate))
        chosen = rng.choice(
            available_idx, size=min(n_to_null, available_idx.size), replace=False
        )
        shifted.loc[chosen, col] = np.nan
    return shifted


def generate_shift_scenarios(
    df: pd.DataFrame,
    max_numeric_cols: int = 20,
    max_categorical_cols: int = 20,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    numeric_cols = [
        col for col in df.select_dtypes(include=[np.number]).columns if col != "TransactionID"
    ][:max_numeric_cols]
    categorical_cols = [
        col for col in df.select_dtypes(include=["object", "category"]).columns
    ][:max_categorical_cols]

    scenarios = {
        "mean_shift": apply_mean_shift(df, columns=numeric_cols, shift_strength=0.8),
        "category_mix_shift": apply_category_shift(
            df, columns=categorical_cols, majority_boost=0.35, seed=seed
        ),
        "missingness_shift": apply_missingness_shift(
            df,
            columns=(numeric_cols[:10] + categorical_cols[:10]),
            additional_missing_rate=0.2,
            seed=seed,
        ),
    }
    return scenarios

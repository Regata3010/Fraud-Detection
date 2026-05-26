from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

PSILevel = Literal["low", "moderate", "high"]


def _psi_from_proportions(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-6) -> float:
    expected_safe = np.clip(expected, eps, None)
    actual_safe = np.clip(actual, eps, None)
    return float(np.sum((actual_safe - expected_safe) * np.log(actual_safe / expected_safe)))


def calculate_numeric_psi(
    expected: pd.Series,
    actual: pd.Series,
    buckets: int = 10,
    strategy: Literal["quantile", "uniform"] = "quantile",
) -> float:
    expected_vals = pd.to_numeric(expected, errors="coerce").dropna().to_numpy()
    actual_vals = pd.to_numeric(actual, errors="coerce").dropna().to_numpy()
    if expected_vals.size == 0 or actual_vals.size == 0:
        raise ValueError("Numeric PSI requires non-empty expected and actual values.")

    if strategy == "quantile":
        edges = np.quantile(expected_vals, np.linspace(0.0, 1.0, buckets + 1))
        edges = np.unique(edges)
    elif strategy == "uniform":
        min_val = float(np.min(expected_vals))
        max_val = float(np.max(expected_vals))
        edges = np.linspace(min_val, max_val, buckets + 1)
    else:
        raise ValueError(f"Unsupported binning strategy: {strategy}")

    if edges.size < 3:
        min_val = float(np.min(expected_vals))
        max_val = float(np.max(expected_vals)) + 1e-6
        edges = np.linspace(min_val, max_val, buckets + 1)

    edges[0] = -np.inf
    edges[-1] = np.inf

    expected_hist, _ = np.histogram(expected_vals, bins=edges)
    actual_hist, _ = np.histogram(actual_vals, bins=edges)
    expected_pct = expected_hist / np.sum(expected_hist)
    actual_pct = actual_hist / np.sum(actual_hist)
    return _psi_from_proportions(expected_pct, actual_pct)


def calculate_categorical_psi(expected: pd.Series, actual: pd.Series) -> float:
    expected_counts = expected.fillna("__MISSING__").astype(str).value_counts(normalize=True)
    actual_counts = actual.fillna("__MISSING__").astype(str).value_counts(normalize=True)
    categories = sorted(set(expected_counts.index).union(actual_counts.index))
    expected_pct = np.array([expected_counts.get(cat, 0.0) for cat in categories], dtype=float)
    actual_pct = np.array([actual_counts.get(cat, 0.0) for cat in categories], dtype=float)
    return _psi_from_proportions(expected_pct, actual_pct)


@dataclass
class PSIDriftDetector:
    buckets: int = 10
    threshold_moderate: float = 0.1
    threshold_high: float = 0.25
    numeric_strategy: Literal["quantile", "uniform"] = "quantile"

    def __post_init__(self) -> None:
        self._reference: pd.DataFrame | None = None
        self._feature_types: dict[str, str] = {}

    def fit(self, reference_df: pd.DataFrame) -> "PSIDriftDetector":
        if reference_df.empty:
            raise ValueError("Reference dataframe cannot be empty.")
        self._reference = reference_df.copy()
        self._feature_types = {
            col: (
                "numeric"
                if pd.api.types.is_numeric_dtype(reference_df[col])
                else "categorical"
            )
            for col in reference_df.columns
        }
        return self

    def score(self, current_df: pd.DataFrame) -> pd.DataFrame:
        if self._reference is None:
            raise RuntimeError("PSIDriftDetector must be fitted before scoring.")

        missing = [col for col in self._reference.columns if col not in current_df.columns]
        if missing:
            raise KeyError(f"Current dataframe missing required features: {missing}")

        records = []
        for col in self._reference.columns:
            ref = self._reference[col]
            cur = current_df[col]
            if self._feature_types[col] == "numeric":
                psi = calculate_numeric_psi(
                    expected=ref,
                    actual=cur,
                    buckets=self.buckets,
                    strategy=self.numeric_strategy,
                )
            else:
                psi = calculate_categorical_psi(expected=ref, actual=cur)
            records.append({"feature": col, "psi": psi, "level": self._level(psi)})

        return pd.DataFrame.from_records(records).sort_values(
            by="psi", ascending=False
        ).reset_index(drop=True)

    def _level(self, psi_value: float) -> PSILevel:
        if psi_value >= self.threshold_high:
            return "high"
        if psi_value >= self.threshold_moderate:
            return "moderate"
        return "low"

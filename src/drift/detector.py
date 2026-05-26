from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

DriftLevel = Literal["stable", "monitor", "significant"]


def compute_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if expected.size == 0 or actual.size == 0:
        raise ValueError("PSI requires non-empty expected and actual arrays.")

    breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    breakpoints = np.unique(breakpoints)
    if breakpoints.size < 3:
        max_value = float(np.max(expected)) + 1e-6
        min_value = float(np.min(expected))
        breakpoints = np.linspace(min_value, max_value, buckets + 1)

    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    expected_pct = np.histogram(expected, breakpoints)[0] / max(len(expected), 1)
    actual_pct = np.histogram(actual, breakpoints)[0] / max(len(actual), 1)
    expected_pct = np.clip(expected_pct, 1e-6, None)
    actual_pct = np.clip(actual_pct, 1e-6, None)
    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


def compute_categorical_psi(expected: pd.Series, actual: pd.Series) -> float:
    expected_dist = expected.fillna("__MISSING__").astype(str).value_counts(normalize=True)
    actual_dist = actual.fillna("__MISSING__").astype(str).value_counts(normalize=True)
    keys = sorted(set(expected_dist.index).union(actual_dist.index))
    expected_pct = np.array([expected_dist.get(k, 0.0) for k in keys], dtype=float)
    actual_pct = np.array([actual_dist.get(k, 0.0) for k in keys], dtype=float)
    expected_pct = np.clip(expected_pct, 1e-6, None)
    actual_pct = np.clip(actual_pct, 1e-6, None)
    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


@dataclass
class DriftDetector:
    psi_threshold_significant: float = 0.2
    psi_threshold_monitor: float = 0.1
    ks_alpha: float = 0.05
    buckets: int = 10

    def __post_init__(self) -> None:
        self.reference_: pd.DataFrame | None = None
        self.feature_types_: dict[str, str] = {}

    def fit(self, reference_df: pd.DataFrame) -> "DriftDetector":
        if reference_df.empty:
            raise ValueError("reference_df cannot be empty.")
        self.reference_ = reference_df.copy()
        self.feature_types_ = {
            col: (
                "numeric"
                if pd.api.types.is_numeric_dtype(reference_df[col])
                else "categorical"
            )
            for col in reference_df.columns
        }
        return self

    def score(self, current_df: pd.DataFrame) -> pd.DataFrame:
        if self.reference_ is None:
            raise RuntimeError("DriftDetector must be fitted before score().")

        missing = [col for col in self.reference_.columns if col not in current_df.columns]
        if missing:
            raise KeyError(f"current_df missing required columns: {missing}")

        records: list[dict[str, float | str | bool]] = []
        for col in self.reference_.columns:
            ref = self.reference_[col]
            cur = current_df[col]
            if self.feature_types_[col] == "numeric":
                psi = compute_psi(ref.to_numpy(), cur.to_numpy(), buckets=self.buckets)
                ks_stat, ks_pvalue = ks_2samp(
                    ref.dropna().to_numpy(),
                    cur.dropna().to_numpy(),
                    alternative="two-sided",
                    mode="auto",
                )
            else:
                psi = compute_categorical_psi(ref, cur)
                ks_stat, ks_pvalue = np.nan, np.nan
            level = self._level(psi)
            significant = (psi >= self.psi_threshold_significant) or (
                np.isfinite(ks_pvalue) and ks_pvalue < self.ks_alpha
            )
            records.append(
                {
                    "feature": col,
                    "psi": float(psi),
                    "ks_stat": float(ks_stat) if np.isfinite(ks_stat) else np.nan,
                    "ks_pvalue": float(ks_pvalue) if np.isfinite(ks_pvalue) else np.nan,
                    "level": level,
                    "is_significant": bool(significant),
                }
            )

        return pd.DataFrame.from_records(records).sort_values("psi", ascending=False)

    def _level(self, psi: float) -> DriftLevel:
        if psi >= self.psi_threshold_significant:
            return "significant"
        if psi >= self.psi_threshold_monitor:
            return "monitor"
        return "stable"

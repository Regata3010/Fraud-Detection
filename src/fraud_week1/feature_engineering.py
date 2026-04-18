from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


@dataclass
class FeatureEngineeringConfig:
    missing_indicator_threshold: float = 0.1
    max_categorical_features: int = 300


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """Reusable feature pipeline for local fraud baseline training."""

    def __init__(self, config: FeatureEngineeringConfig | None = None):
        self.config = config or FeatureEngineeringConfig()
        self.numeric_cols_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.medians_: dict[str, float] = {}
        self.freq_maps_: dict[str, dict[str, float]] = {}
        self.missing_indicator_cols_: list[str] = []
        self.output_columns_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FraudFeatureEngineer":
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FraudFeatureEngineer expects a pandas DataFrame input.")

        self.numeric_cols_ = [
            col
            for col in X.select_dtypes(include=[np.number]).columns
            if col not in {"TransactionID", "isFraud"}
        ]
        self.categorical_cols_ = [
            col for col in X.select_dtypes(include=["object", "category"]).columns
        ][: self.config.max_categorical_features]

        missing_ratio = X.isna().mean()
        self.missing_indicator_cols_ = [
            col
            for col, ratio in missing_ratio.items()
            if ratio >= self.config.missing_indicator_threshold
        ]

        self.medians_ = {col: float(X[col].median()) for col in self.numeric_cols_}
        self.freq_maps_ = {}
        for col in self.categorical_cols_:
            freq = X[col].astype(str).fillna("__MISSING__").value_counts(normalize=True)
            self.freq_maps_[col] = freq.to_dict()

        transformed = self._transform_core(X)
        self.output_columns_ = transformed.columns.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.output_columns_:
            raise RuntimeError("FraudFeatureEngineer is not fitted yet.")
        transformed = self._transform_core(X)
        for col in self.output_columns_:
            if col not in transformed.columns:
                transformed[col] = 0.0
        transformed = transformed[self.output_columns_]
        return transformed.astype(np.float32)

    def fit_transform(
        self, X: pd.DataFrame, y: pd.Series | None = None, **fit_params: object
    ) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def _transform_core(self, X: pd.DataFrame) -> pd.DataFrame:
        transformed = pd.DataFrame(index=X.index)

        for col in self.numeric_cols_:
            values = X[col] if col in X.columns else pd.Series(np.nan, index=X.index)
            transformed[col] = values.fillna(self.medians_.get(col, 0.0))

        for col in self.categorical_cols_:
            values = (
                X[col].astype(str).fillna("__MISSING__")
                if col in X.columns
                else pd.Series("__MISSING__", index=X.index)
            )
            freq_map = self.freq_maps_.get(col, {})
            transformed[f"{col}__freq"] = values.map(freq_map).fillna(0.0)

        for col in self.missing_indicator_cols_:
            values = X[col] if col in X.columns else pd.Series(np.nan, index=X.index)
            transformed[f"{col}__missing"] = values.isna().astype(np.float32)

        if "TransactionAmt" in X.columns:
            transformed["TransactionAmt__log1p"] = np.log1p(
                X["TransactionAmt"].fillna(0).clip(lower=0)
            )

        if "TransactionDT" in X.columns:
            transaction_time = X["TransactionDT"].fillna(0)
            transformed["TransactionDT__hour"] = ((transaction_time // 3600) % 24).astype(
                np.float32
            )
            transformed["TransactionDT__day"] = ((transaction_time // 86400) % 7).astype(
                np.float32
            )

        transformed = transformed.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return transformed

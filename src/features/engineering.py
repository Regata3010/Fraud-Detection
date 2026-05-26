from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


@dataclass
class FeatureConfig:
    target_col: str = "isFraud"
    fallback_rate: float = 0.035
    add_log_amount: bool = True


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """Feature engineering for local and AWS training paths."""

    def __init__(self, config: FeatureConfig | None = None):
        self.config = config or FeatureConfig()
        self.card_amount_mean_: dict[str, float] = {}
        self.email_risk_: dict[str, float] = {}
        self.card_common_addr1_: dict[str, float] = {}
        self.card_common_addr2_: dict[str, float] = {}
        self.category_freqs_: dict[str, dict[str, float]] = {}
        self.numeric_fill_: dict[str, float] = {}
        self.feature_columns_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FraudFeatureEngineer":
        frame = X.copy()
        target = y if y is not None else frame.get(self.config.target_col)

        if target is not None:
            target = pd.Series(target, index=frame.index).astype(float)
            self.config.fallback_rate = float(target.mean())

        card_key = self._card_key(frame)
        if "TransactionAmt" in frame.columns:
            amount_mean = (
                pd.DataFrame({"card_key": card_key, "TransactionAmt": frame["TransactionAmt"]})
                .groupby("card_key")["TransactionAmt"]
                .mean()
            )
            self.card_amount_mean_ = amount_mean.to_dict()

        if target is not None and "P_emaildomain" in frame.columns:
            email_risk = (
                pd.DataFrame({"domain": frame["P_emaildomain"].astype(str), "target": target})
                .groupby("domain")["target"]
                .mean()
            )
            self.email_risk_ = email_risk.to_dict()

        if "addr1" in frame.columns:
            addr1_mode = (
                pd.DataFrame({"card_key": card_key, "addr1": frame["addr1"]})
                .dropna()
                .groupby("card_key")["addr1"]
                .agg(lambda values: values.mode().iloc[0])
            )
            self.card_common_addr1_ = addr1_mode.to_dict()

        if "addr2" in frame.columns:
            addr2_mode = (
                pd.DataFrame({"card_key": card_key, "addr2": frame["addr2"]})
                .dropna()
                .groupby("card_key")["addr2"]
                .agg(lambda values: values.mode().iloc[0])
            )
            self.card_common_addr2_ = addr2_mode.to_dict()

        categorical_cols = [
            col
            for col in frame.select_dtypes(include=["object", "category"]).columns
            if col not in {"P_emaildomain", "R_emaildomain"}
        ]
        for col in categorical_cols:
            self.category_freqs_[col] = (
                frame[col].astype(str).fillna("missing").value_counts(normalize=True).to_dict()
            )

        probe = self._transform_core(frame)
        self.numeric_fill_ = {
            col: float(probe[col].median())
            for col in probe.columns
            if pd.api.types.is_numeric_dtype(probe[col])
        }
        self.feature_columns_ = probe.columns.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.feature_columns_:
            raise RuntimeError("FraudFeatureEngineer must be fitted before transform().")

        transformed = self._transform_core(X.copy())
        for col in self.feature_columns_:
            if col not in transformed.columns:
                transformed[col] = 0.0
        transformed = transformed[self.feature_columns_]

        for col, median in self.numeric_fill_.items():
            if col in transformed.columns:
                transformed[col] = transformed[col].replace([np.inf, -np.inf], np.nan).fillna(median)

        return transformed.astype(np.float32)

    def fit_transform(
        self, X: pd.DataFrame, y: pd.Series | None = None, **fit_params: object
    ) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def _card_key(self, frame: pd.DataFrame) -> pd.Series:
        card_col = "card1" if "card1" in frame.columns else "TransactionID"
        return frame[card_col].astype(str).fillna("missing_card")

    def _transform_core(self, frame: pd.DataFrame) -> pd.DataFrame:
        card_key = self._card_key(frame)
        out = pd.DataFrame(index=frame.index)

        numeric_cols = [
            col
            for col in frame.select_dtypes(include=[np.number]).columns
            if col not in {self.config.target_col, "TransactionID"}
        ]
        for col in numeric_cols:
            out[col] = frame[col]

        if "TransactionDT" in frame.columns:
            hours = (frame["TransactionDT"].fillna(0) // 3600) % 24
            out["hour"] = hours.astype(float)
            out["day_of_week"] = ((frame["TransactionDT"].fillna(0) // 86400) % 7).astype(float)
            out["is_night"] = ((hours <= 5) | (hours >= 22)).astype(float)

        if "TransactionAmt" in frame.columns:
            amt = frame["TransactionAmt"].fillna(0)
            if self.config.add_log_amount:
                out["TransactionAmt_log1p"] = np.log1p(amt.clip(lower=0))
            baseline = card_key.map(self.card_amount_mean_).fillna(amt.median())
            out["amount_vs_card_mean_ratio"] = (amt / (baseline + 1e-6)).astype(float)
            if "TransactionDT" in frame.columns:
                day_bucket = (frame["TransactionDT"].fillna(0) // 86400).astype(int)
                group_counts = (
                    pd.DataFrame({"card_key": card_key, "day_bucket": day_bucket})
                    .groupby(["card_key", "day_bucket"])
                    .size()
                    .rename("daily_tx_count_per_card")
                    .reset_index()
                )
                merged = pd.DataFrame({"card_key": card_key, "day_bucket": day_bucket}).merge(
                    group_counts, on=["card_key", "day_bucket"], how="left"
                )
                out["daily_tx_count_per_card"] = merged["daily_tx_count_per_card"].fillna(1).astype(
                    float
                )

        if "P_emaildomain" in frame.columns:
            domain = frame["P_emaildomain"].astype(str).fillna("missing_domain")
            out["email_domain_risk"] = domain.map(self.email_risk_).fillna(
                self.config.fallback_rate
            )

        if "R_emaildomain" in frame.columns and "P_emaildomain" in frame.columns:
            out["email_domain_mismatch"] = (
                frame["P_emaildomain"].astype(str).fillna("missing")
                != frame["R_emaildomain"].astype(str).fillna("missing")
            ).astype(float)

        if "addr1" in frame.columns:
            expected_addr1 = card_key.map(self.card_common_addr1_)
            out["card_addr1_mismatch"] = (
                frame["addr1"].fillna(-1).astype(float) != expected_addr1.fillna(-1).astype(float)
            ).astype(float)

        if "addr2" in frame.columns:
            expected_addr2 = card_key.map(self.card_common_addr2_)
            out["card_addr2_mismatch"] = (
                frame["addr2"].fillna(-1).astype(float) != expected_addr2.fillna(-1).astype(float)
            ).astype(float)

        v_cols = [col for col in frame.columns if col.startswith("V")]
        if v_cols:
            out["v_null_count"] = frame[v_cols].isna().sum(axis=1).astype(float)
            out["v_null_ratio"] = (out["v_null_count"] / max(len(v_cols), 1)).astype(float)

        for col, freqs in self.category_freqs_.items():
            if col in frame.columns:
                values = frame[col].astype(str).fillna("missing")
                out[f"{col}_freq"] = values.map(freqs).fillna(0.0).astype(float)

        out = out.replace([np.inf, -np.inf], np.nan)
        return out

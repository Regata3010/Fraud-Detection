from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from features.engineering import FraudFeatureEngineer


def _sample_frame(n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {
            "TransactionID": np.arange(n),
            "TransactionDT": rng.integers(1, 800000, size=n),
            "TransactionAmt": rng.normal(loc=150, scale=60, size=n).clip(1, None),
            "card1": rng.choice([1111, 2222, 3333], size=n),
            "addr1": rng.choice([100, 200, 300], size=n),
            "addr2": rng.choice([10, 20], size=n),
            "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", "hotmail.com"], size=n),
            "R_emaildomain": rng.choice(["gmail.com", "yahoo.com", "hotmail.com"], size=n),
            "ProductCD": rng.choice(["W", "H", "C"], size=n),
            "V1": rng.normal(size=n),
            "V2": rng.normal(size=n),
            "isFraud": rng.choice([0, 1], p=[0.965, 0.035], size=n),
        }
    )
    frame.loc[frame.sample(frac=0.2, random_state=1).index, "V1"] = np.nan
    frame.loc[frame.sample(frac=0.3, random_state=2).index, "V2"] = np.nan
    return frame


class TestFeatureEngineering(unittest.TestCase):
    def test_required_features_created(self) -> None:
        df = _sample_frame()
        X = df.drop(columns=["isFraud"])
        y = df["isFraud"]

        engineer = FraudFeatureEngineer().fit(X, y)
        transformed = engineer.transform(X)

        required = {
            "hour",
            "day_of_week",
            "is_night",
            "amount_vs_card_mean_ratio",
            "daily_tx_count_per_card",
            "email_domain_risk",
            "email_domain_mismatch",
            "card_addr1_mismatch",
            "card_addr2_mismatch",
            "v_null_count",
            "v_null_ratio",
        }
        self.assertTrue(required.issubset(set(transformed.columns)))

    def test_transform_is_stable_for_new_rows(self) -> None:
        train = _sample_frame(200)
        infer = _sample_frame(50)
        engineer = FraudFeatureEngineer().fit(train.drop(columns=["isFraud"]), train["isFraud"])
        transformed = engineer.transform(infer.drop(columns=["isFraud"]))
        self.assertEqual(transformed.shape[0], 50)
        self.assertEqual(transformed.shape[1], len(engineer.feature_columns_))


if __name__ == "__main__":
    unittest.main()

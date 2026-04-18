from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from fraud_week1.drift_simulator import (
    apply_category_shift,
    apply_mean_shift,
    apply_missingness_shift,
    generate_shift_scenarios,
)


def _sample_df() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    return pd.DataFrame(
        {
            "num_a": rng.normal(size=2_000),
            "num_b": rng.normal(loc=3.0, size=2_000),
            "cat_a": np.where(rng.uniform(size=2_000) > 0.8, "B", "A"),
            "cat_b": np.where(rng.uniform(size=2_000) > 0.7, "Y", "X"),
        }
    )


class TestDriftSimulator(unittest.TestCase):
    def test_mean_shift_increases_numeric_mean(self) -> None:
        df = _sample_df()
        shifted = apply_mean_shift(df, columns=["num_a", "num_b"], shift_strength=1.0)
        self.assertGreater(float(shifted["num_a"].mean()), float(df["num_a"].mean()))
        self.assertGreater(float(shifted["num_b"].mean()), float(df["num_b"].mean()))

    def test_category_shift_increases_majority_share(self) -> None:
        df = _sample_df()
        before_majority = float((df["cat_a"] == "A").mean())
        shifted = apply_category_shift(df, columns=["cat_a"], majority_boost=0.5, seed=42)
        after_majority = float((shifted["cat_a"] == "A").mean())
        self.assertGreater(after_majority, before_majority)

    def test_missingness_shift_increases_null_rate(self) -> None:
        df = _sample_df()
        before_missing = float(df["num_a"].isna().mean())
        shifted = apply_missingness_shift(
            df, columns=["num_a"], additional_missing_rate=0.2
        )
        after_missing = float(shifted["num_a"].isna().mean())
        self.assertGreater(after_missing, before_missing)

    def test_generate_shift_scenarios_returns_three_cases(self) -> None:
        df = _sample_df()
        scenarios = generate_shift_scenarios(df)
        self.assertEqual(
            set(scenarios.keys()),
            {"mean_shift", "category_mix_shift", "missingness_shift"},
        )


if __name__ == "__main__":
    unittest.main()

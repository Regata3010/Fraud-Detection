from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from fraud_week1.psi import (
    PSIDriftDetector,
    calculate_categorical_psi,
    calculate_numeric_psi,
)


class TestPSI(unittest.TestCase):
    def test_numeric_psi_low_for_same_distribution(self) -> None:
        expected = pd.Series(np.random.default_rng(42).normal(size=2_000))
        actual = expected.sample(frac=1.0, random_state=42).reset_index(drop=True)
        psi = calculate_numeric_psi(expected, actual)
        self.assertLess(psi, 0.02)

    def test_numeric_psi_higher_for_shifted_distribution(self) -> None:
        rng = np.random.default_rng(42)
        expected = pd.Series(rng.normal(size=2_000))
        actual = pd.Series(rng.normal(loc=1.5, size=2_000))
        psi = calculate_numeric_psi(expected, actual)
        self.assertGreater(psi, 0.2)

    def test_categorical_psi_detects_mix_change(self) -> None:
        expected = pd.Series(["A"] * 900 + ["B"] * 100)
        actual = pd.Series(["A"] * 650 + ["B"] * 350)
        psi = calculate_categorical_psi(expected, actual)
        self.assertGreater(psi, 0.1)

    def test_detector_returns_levels(self) -> None:
        reference = pd.DataFrame(
            {
                "num": np.random.default_rng(1).normal(size=1_000),
                "cat": ["X"] * 900 + ["Y"] * 100,
            }
        )
        current = pd.DataFrame(
            {
                "num": np.random.default_rng(2).normal(loc=2.0, size=1_000),
                "cat": ["X"] * 500 + ["Y"] * 500,
            }
        )
        detector = PSIDriftDetector().fit(reference)
        scored = detector.score(current)
        self.assertTrue({"feature", "psi", "level"} <= set(scored.columns))
        self.assertIn("high", set(scored["level"]))


if __name__ == "__main__":
    unittest.main()

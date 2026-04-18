from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from drift.detector import DriftDetector, compute_psi


class TestDriftDetector(unittest.TestCase):
    def test_compute_psi_is_low_for_same_distribution(self) -> None:
        rng = np.random.default_rng(42)
        expected = rng.normal(size=2000)
        actual = expected.copy()
        psi = compute_psi(expected, actual)
        self.assertLess(psi, 0.05)

    def test_detector_flags_significant_drift(self) -> None:
        rng = np.random.default_rng(42)
        ref = pd.DataFrame(
            {
                "num": rng.normal(0, 1, size=2000),
                "cat": rng.choice(["A", "B"], p=[0.8, 0.2], size=2000),
            }
        )
        cur = pd.DataFrame(
            {
                "num": rng.normal(2, 1, size=2000),
                "cat": rng.choice(["A", "B"], p=[0.4, 0.6], size=2000),
            }
        )
        detector = DriftDetector().fit(ref)
        scored = detector.score(cur)
        self.assertIn("is_significant", scored.columns)
        self.assertTrue(bool(scored["is_significant"].any()))


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

from monitoring.datadog_metrics import (
    publish_drift_alert,
    publish_inference_metrics,
    publish_model_metrics,
    publish_psi_scores,
)


class TestDatadogMetrics(unittest.TestCase):
    def test_publish_psi_scores_dry_run(self) -> None:
        payload = publish_psi_scores({"V1": 0.23, "V2": 0.08}, dry_run=True)
        self.assertEqual(len(payload), 2)
        self.assertEqual(payload[0]["metric"], "fraud.model.psi")

    def test_publish_model_metrics_dry_run(self) -> None:
        payload = publish_model_metrics(auc=0.93, recall=0.82, fpr=0.06, dry_run=True)
        self.assertEqual(len(payload), 3)
        metric_names = {row["metric"] for row in payload}
        self.assertEqual(metric_names, {"fraud.model.auc", "fraud.model.recall", "fraud.model.fpr"})

    def test_publish_inference_metrics_dry_run(self) -> None:
        payload = publish_inference_metrics(latency_ms=52.3, fraud_prob=0.91, dry_run=True)
        self.assertEqual(len(payload), 2)

    def test_publish_drift_alert_dry_run(self) -> None:
        payload = publish_drift_alert(feature="TransactionAmt", psi=0.31, dry_run=True)
        self.assertEqual(payload["title"], "Drift Detected")
        self.assertIn("TransactionAmt", payload["text"])


if __name__ == "__main__":
    unittest.main()

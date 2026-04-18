from __future__ import annotations

import os
from typing import Iterable

from datadog import initialize, statsd

_INITIALIZED = False


def _init_datadog() -> None:
    global _INITIALIZED
    if _INITIALIZED:
        return
    api_key = os.environ.get("DD_API_KEY")
    app_key = os.environ.get("DD_APP_KEY")
    if not api_key or not app_key:
        raise EnvironmentError("DD_API_KEY and DD_APP_KEY must be set for Datadog metrics.")
    initialize(api_key=api_key, app_key=app_key)
    _INITIALIZED = True


def publish_psi_scores(psi_scores: dict[str, float], dry_run: bool = False) -> list[dict[str, object]]:
    if dry_run:
        return [
            {"metric": "fraud.model.psi", "value": float(score), "tags": [f"feature:{feature}"]}
            for feature, score in psi_scores.items()
        ]
    _init_datadog()
    for feature, score in psi_scores.items():
        statsd.gauge("fraud.model.psi", float(score), tags=[f"feature:{feature}"])
    return []


def publish_model_metrics(
    auc: float,
    recall: float,
    fpr: float,
    dry_run: bool = False,
) -> list[dict[str, object]]:
    payload = [
        {"metric": "fraud.model.auc", "value": float(auc)},
        {"metric": "fraud.model.recall", "value": float(recall)},
        {"metric": "fraud.model.fpr", "value": float(fpr)},
    ]
    if dry_run:
        return payload
    _init_datadog()
    statsd.gauge("fraud.model.auc", float(auc))
    statsd.gauge("fraud.model.recall", float(recall))
    statsd.gauge("fraud.model.fpr", float(fpr))
    return payload


def publish_inference_metrics(
    latency_ms: float,
    fraud_prob: float,
    dry_run: bool = False,
) -> list[dict[str, object]]:
    payload = [
        {"metric": "fraud.inference.latency", "value": float(latency_ms), "type": "timing"},
        {"metric": "fraud.predictions.score", "value": float(fraud_prob), "type": "gauge"},
    ]
    if dry_run:
        return payload
    _init_datadog()
    statsd.timing("fraud.inference.latency", float(latency_ms))
    statsd.gauge("fraud.predictions.score", float(fraud_prob))
    return payload


def publish_drift_alert(
    feature: str,
    psi: float,
    threshold: float = 0.2,
    dry_run: bool = False,
) -> dict[str, object]:
    event_payload = {
        "title": "Drift Detected",
        "text": f"Feature {feature} PSI={psi:.3f} exceeds threshold {threshold}",
        "alert_type": "error",
        "tags": [f"feature:{feature}", "severity:high"],
    }
    if dry_run:
        return event_payload
    _init_datadog()
    statsd.event(
        event_payload["title"],
        event_payload["text"],
        alert_type=event_payload["alert_type"],
        tags=event_payload["tags"],
    )
    return event_payload


# Compatibility helpers for existing call shapes.
def publish_psi_metrics(
    feature_psi: Iterable[tuple[str, float]],
    dry_run: bool = False,
) -> list[dict[str, object]]:
    return publish_psi_scores(dict(feature_psi), dry_run=dry_run)


def publish_model_auc(auc_value: float, dry_run: bool = False) -> list[dict[str, object]]:
    return publish_model_metrics(auc=auc_value, recall=0.0, fpr=0.0, dry_run=dry_run)


def publish_endpoint_latency(
    p99_ms: float,
    endpoint_name: str,
    dry_run: bool = False,
) -> list[dict[str, object]]:
    payload = publish_inference_metrics(latency_ms=p99_ms, fraud_prob=0.0, dry_run=dry_run)
    if dry_run:
        for item in payload:
            item["tags"] = [f"endpoint:{endpoint_name}"]
    return payload

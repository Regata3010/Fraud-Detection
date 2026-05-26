from __future__ import annotations

import os
import time
from typing import Iterable

from datadog import initialize, api

_INITIALIZED = False


def _init_datadog() -> bool:
    global _INITIALIZED
    if _INITIALIZED:
        return True
    api_key = os.environ.get("DD_API_KEY")
    app_key = os.environ.get("DD_APP_KEY")
    # Change default to US5 based on your screenshot
    site = os.environ.get("DD_SITE", "us5.datadoghq.com") 
    if not api_key or not app_key:
        print("WARNING: DD_API_KEY or DD_APP_KEY not set. Datadog metrics disabled.")
        return False
    try:
        initialize(api_key=api_key, app_key=app_key, api_host=f"https://api.{site}")
        _INITIALIZED = True
        return True
    except Exception as e:
        print(f"WARNING: Failed to initialize Datadog: {e}. Metrics disabled.")
        return False


def publish_psi_scores(psi_scores: dict[str, float], dry_run: bool = False) -> list[dict[str, object]]:
    now = time.time()
    if dry_run:
        return [
            {"metric": "fraud.model.psi", "points": [(now, float(score))], "tags": [f"feature:{feature}"]}
            for feature, score in psi_scores.items()
        ]
    if not _init_datadog():
        return []
    
    for feature, score in psi_scores.items():
        api.Metric.send(
            metric="fraud.model.psi",
            points=[(now, float(score))],
            tags=[f"feature:{feature}"],
            type="gauge"
        )
    return []


def publish_model_metrics(
    auc: float,
    recall: float,
    fpr: float,
    dry_run: bool = False,
) -> list[dict[str, object]]:
    now = time.time()
    payload = [
        {"metric": "fraud.model.auc", "points": [(now, float(auc))], "type": "gauge"},
        {"metric": "fraud.model.recall", "points": [(now, float(recall))], "type": "gauge"},
        {"metric": "fraud.model.fpr", "points": [(now, float(fpr))], "type": "gauge"},
    ]
    if dry_run:
        return payload
    if not _init_datadog():
        return payload
    
    api.Metric.send(payload)
    return payload


def publish_inference_metrics(
    latency_ms: float,
    fraud_prob: float,
    dry_run: bool = False,
) -> list[dict[str, object]]:
    now = time.time()
    payload = [
        {"metric": "fraud.inference.latency", "points": [(now, float(latency_ms))], "type": "gauge"},
        {"metric": "fraud.predictions.score", "points": [(now, float(fraud_prob))], "type": "gauge"},
    ]
    if dry_run:
        return payload
    if not _init_datadog():
        return payload
        
    api.Metric.send(metrics=payload)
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
    if not _init_datadog():
        return event_payload
    
    api.Event.create(
        title=event_payload["title"],
        text=event_payload["text"],
        alert_type=event_payload["alert_type"],
        tags=event_payload["tags"]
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

from __future__ import annotations

import argparse
import json
import os

from datadog import api, initialize


def _init_datadog() -> None:
    api_key = os.environ.get("DD_API_KEY")
    app_key = os.environ.get("DD_APP_KEY")
    if not api_key or not app_key:
        raise EnvironmentError("DD_API_KEY and DD_APP_KEY must be set.")
    initialize(api_key=api_key, app_key=app_key)


def create_drift_monitor(
    webhook_url: str,
    monitor_name: str = "Fraud Drift PSI Monitor",
    threshold: float = 0.2,
) -> dict:
    query = (
        f"avg(last_10m):avg:fraud.model.psi{{*}} > {threshold}"
    )
    message = (
        "PSI drift threshold breached for two checks. Trigger retraining.\n"
        f"@webhook-{webhook_url}"
    )
    payload = {
        "name": monitor_name,
        "type": "query alert",
        "query": query,
        "message": message,
        "options": {
            "thresholds": {"critical": threshold},
            "evaluation_delay": 0,
            "notify_no_data": False,
            "renotify_interval": 0,
            "require_full_window": True,
            "new_group_delay": 0,
            "include_tags": True,
            "escalation_message": "",
        },
        "tags": ["project:fraud-detection", "component:drift-monitor"],
    }
    return api.Monitor.create(**payload)


def create_system_dashboard(title: str = "Fraud Detection System Health") -> dict:
    dashboard = {
        "title": title,
        "layout_type": "ordered",
        "widgets": [
            {
                "definition": {
                    "type": "timeseries",
                    "title": "Latency p99",
                    "requests": [{"q": "p99:fraud.inference.latency{*}"}],
                }
            },
            {
                "definition": {
                    "type": "timeseries",
                    "title": "Request volume",
                    "requests": [{"q": "sum:fraud.inference.requests{*}"}],
                }
            },
            {
                "definition": {
                    "type": "timeseries",
                    "title": "Error rate",
                    "requests": [{"q": "avg:fraud.inference.error_rate{*}"}],
                }
            },
            {
                "definition": {
                    "type": "timeseries",
                    "title": "AUC / Recall / FPR",
                    "requests": [
                        {"q": "avg:fraud.model.auc{*}"},
                        {"q": "avg:fraud.model.recall{*}"},
                        {"q": "avg:fraud.model.fpr{*}"},
                    ],
                }
            },
            {
                "definition": {
                    "type": "query_table",
                    "title": "PSI per feature",
                    "requests": [{"q": "avg:fraud.model.psi{*} by {feature}"}],
                }
            },
        ],
        "tags": ["project:fraud-detection", "component:observability"],
    }
    return api.Dashboard.create(**dashboard)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Datadog monitor/dashboard setup utility.")
    parser.add_argument("--webhook-url", default=os.environ.get("AZURE_FUNCTION_WEBHOOK_URL"))
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--monitor-only", action="store_true")
    parser.add_argument("--dashboard-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _init_datadog()
    outputs: dict[str, dict] = {}

    if args.dashboard_only:
        outputs["dashboard"] = create_system_dashboard()
    elif args.monitor_only:
        if not args.webhook_url:
            raise EnvironmentError("Provide --webhook-url or AZURE_FUNCTION_WEBHOOK_URL.")
        outputs["monitor"] = create_drift_monitor(
            webhook_url=args.webhook_url,
            threshold=args.threshold,
        )
    else:
        if not args.webhook_url:
            raise EnvironmentError("Provide --webhook-url or AZURE_FUNCTION_WEBHOOK_URL.")
        outputs["monitor"] = create_drift_monitor(
            webhook_url=args.webhook_url,
            threshold=args.threshold,
        )
        outputs["dashboard"] = create_system_dashboard()

    print(json.dumps(outputs, indent=2, default=str))


if __name__ == "__main__":
    main()

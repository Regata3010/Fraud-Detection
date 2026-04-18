from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import azure.functions as func
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipelines.azure_ml_pipeline import fraud_detection_pipeline

app = func.FunctionApp()


def _ml_client() -> MLClient:
    subscription_id = os.environ.get("AZURE_SUBSCRIPTION_ID")
    resource_group = os.environ.get("AZURE_RESOURCE_GROUP", "fraud-detection-rg")
    workspace = os.environ.get("AZURE_ML_WORKSPACE", "fraud-ml-workspace")
    if not subscription_id:
        raise EnvironmentError("AZURE_SUBSCRIPTION_ID must be set.")
    return MLClient(
        credential=DefaultAzureCredential(),
        subscription_id=subscription_id,
        resource_group_name=resource_group,
        workspace_name=workspace,
    )


@app.function_name(name="RetriggerTraining")
@app.route(route="retrain", methods=["POST"])
def retrain_trigger(req: func.HttpRequest) -> func.HttpResponse:
    body = req.get_json()
    feature = body.get("feature", "unknown")
    psi = float(body.get("psi", 0.0))
    input_data_uri = body.get("input_data_uri")
    if not input_data_uri:
        return func.HttpResponse(
            json.dumps({"error": "input_data_uri is required"}),
            status_code=400,
            mimetype="application/json",
        )

    ml_client = _ml_client()
    pipeline_job = fraud_detection_pipeline(input_data=input_data_uri)
    created = ml_client.jobs.create_or_update(
        pipeline_job,
        experiment_name=f"drift-retrain-{feature}",
    )

    return func.HttpResponse(
        json.dumps(
            {
                "job_id": created.name,
                "trigger": feature,
                "psi": psi,
                "status": str(created.status),
            }
        ),
        status_code=200,
        mimetype="application/json",
    )

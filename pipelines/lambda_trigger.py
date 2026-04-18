from __future__ import annotations

import json
import os
from typing import Any

from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential

from pipelines.azure_ml_pipeline import fraud_detection_pipeline


class _CompatMLClient:
    """Compatibility client preserving legacy start_pipeline_execution call shape."""

    def __init__(self, region_name: str | None = None):
        self.region_name = region_name

    def start_pipeline_execution(
        self,
        PipelineName: str,
        PipelineExecutionDisplayName: str,
        PipelineParameters: list[dict[str, str]],
    ) -> dict[str, str]:
        subscription_id = os.environ.get("AZURE_SUBSCRIPTION_ID")
        resource_group = os.environ.get("AZURE_RESOURCE_GROUP", "fraud-detection-rg")
        workspace = os.environ.get("AZURE_ML_WORKSPACE", "fraud-ml-workspace")
        input_data_uri = os.environ.get("AZURE_PIPELINE_INPUT_URI")
        if not subscription_id or not input_data_uri:
            raise EnvironmentError(
                "AZURE_SUBSCRIPTION_ID and AZURE_PIPELINE_INPUT_URI must be set."
            )

        reason = "manual"
        for param in PipelineParameters:
            if param.get("Name") == "trigger_reason":
                reason = param.get("Value", "manual")

        ml_client = MLClient(
            credential=DefaultAzureCredential(),
            subscription_id=subscription_id,
            resource_group_name=resource_group,
            workspace_name=workspace,
        )
        job = fraud_detection_pipeline(input_data=input_data_uri)
        created = ml_client.jobs.create_or_update(job, experiment_name=f"compat-trigger-{reason}")
        return {
            "PipelineExecutionArn": created.name,
            "PipelineName": PipelineName,
            "DisplayName": PipelineExecutionDisplayName,
        }


class _CompatBoto3:
    def client(self, service_name: str, region_name: str | None = None) -> _CompatMLClient:
        if service_name != "sagemaker":
            raise ValueError("Only sagemaker-compatible client is supported.")
        return _CompatMLClient(region_name=region_name)


boto3 = _CompatBoto3()


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    pipeline_name = os.environ.get("PIPELINE_NAME", "fraud_detection_pipeline")
    reason = "drift_detected"
    if "Records" in event and event["Records"]:
        first = event["Records"][0]
        if "Sns" in first and "Message" in first["Sns"]:
            try:
                payload = json.loads(first["Sns"]["Message"])
                reason = payload.get("trigger_reason", reason)
            except json.JSONDecodeError:
                reason = "drift_detected"

    response = boto3.client("sagemaker").start_pipeline_execution(
        PipelineName=pipeline_name,
        PipelineExecutionDisplayName="drift-triggered-retrain",
        PipelineParameters=[{"Name": "trigger_reason", "Value": reason}],
    )
    return {"statusCode": 200, "body": json.dumps(response, default=str)}

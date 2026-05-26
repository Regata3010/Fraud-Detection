from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from azure.ai.ml import Input, Output, MLClient, command
from azure.ai.ml.dsl import pipeline
from azure.ai.ml.entities import Environment
from azure.identity import DefaultAzureCredential

CODE_DIR = str(Path(__file__).resolve().parents[1])


def get_ml_client() -> MLClient:
    subscription_id = os.environ.get("AZURE_SUBSCRIPTION_ID")
    if not subscription_id:
        raise EnvironmentError(
            "AZURE_SUBSCRIPTION_ID is missing from environment variables."
        )
    resource_group = os.environ.get("AZURE_RESOURCE_GROUP", "regatasp")
    workspace = os.environ.get("AZURE_ML_WORKSPACE", "fraud-ml")
    return MLClient(
        credential=DefaultAzureCredential(),
        subscription_id=subscription_id,
        resource_group_name=resource_group,
        workspace_name=workspace,
    )


@pipeline(name="fraud_detection_pipeline")
def fraud_detection_pipeline(raw_tx_uri, raw_id_uri):
    # Use curated environment (pre-built by MS)
    env = "azureml:AzureML-sklearn-1.0-ubuntu20.04-py38-cpu@latest"

    # We install requirements at runtime to bypass the 'Image Build' failures
    install_cmd = "pip install -r infrastructure/cloud_requirements.txt && "
    
    # Environment variables to pass to the compute nodes
    env_vars = {
        "AZURE_STORAGE_ACCOUNT": os.environ.get("AZURE_STORAGE_ACCOUNT", ""),
        "AZURE_STORAGE_CONNECTION_STRING": os.environ.get("AZURE_STORAGE_CONNECTION_STRING", ""),
    }

    # processing_step
    processing_step = command(
        name="processing_step",
        display_name="Feature engineering",
        code=CODE_DIR,
        command=(
            install_cmd +
            "python pipelines/adf_etl.py --run-etl "
            "--tx-uri ${{inputs.raw_tx_uri}} "
            "--identity-uri ${{inputs.raw_id_uri}} "
            "--processed-container fraud-processed "
            "--output-blob ${{outputs.output}}"
        ),
        environment_variables=env_vars,
        inputs={
            "raw_tx_uri": Input(type="uri_file", path="${{parent.inputs.raw_tx_uri}}", mode="download"),
            "raw_id_uri": Input(type="uri_file", path="${{parent.inputs.raw_id_uri}}", mode="download"),
        },
        outputs={"output": Output(type="uri_file")},
        compute="fraud-compute",
        environment=env,
    )()

    training_step = command(
        name="training_step",
        display_name="Train ensemble",
        code=CODE_DIR,
        command=install_cmd + "python scripts/train_phase1.py --input-path ${{inputs.processed_data}} --output-dir ${{outputs.output}}",
        environment_variables=env_vars,
        inputs={"processed_data": Input(type="uri_file", path="${{parent.jobs.processing_step.outputs.output}}")},
        outputs={"output": Output(type="uri_folder")},
        compute="fraud-compute",
        environment=env,
    )()

    evaluation_step = command(
        name="evaluation_step",
        display_name="Evaluate model",
        code=CODE_DIR,
        command=install_cmd + "python scripts/evaluate_model.py --input-model ${{inputs.model_artifacts}} --output-metrics ${{outputs.output}}",
        environment_variables=env_vars,
        inputs={"model_artifacts": Input(type="uri_folder", path="${{parent.jobs.training_step.outputs.output}}")},
        outputs={"output": Output(type="uri_file")},
        compute="fraud-compute",
        environment=env,
    )()

    return {
        "trained_model": training_step.outputs.output,
        "pipeline_metrics": evaluation_step.outputs.output,
    }


def submit_pipeline(tx_uri: str, id_uri: str, experiment_name: str = "fraud-detection") -> dict[str, str]:
    client = get_ml_client()
    
    # Force full resource IDs for compute to bypass SDK lookup errors
    compute_id = f"/subscriptions/{client.subscription_id}/resourceGroups/{client.resource_group_name}/providers/Microsoft.MachineLearningServices/workspaces/{client.workspace_name}/computes/fraud-compute"
    
    job = fraud_detection_pipeline(raw_tx_uri=Input(type="uri_file", path=tx_uri), raw_id_uri=Input(type="uri_file", path=id_uri))
    
    # Override compute on all steps
    job.settings.default_compute = compute_id
    for step in job.jobs.values():
        step.compute = compute_id
        
    created = client.jobs.create_or_update(job, experiment_name=experiment_name)
    return {"job_name": created.name, "status": str(created.status)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Azure ML pipeline utility.")
    parser.add_argument("--input-tx-uri", required=True)
    parser.add_argument("--input-id-uri", required=True)
    parser.add_argument("--experiment-name", default="fraud-detection")
    parser.add_argument("--submit", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.submit:
        print(
            json.dumps(
                {
                    "pipeline_name": "fraud_detection_pipeline",
                    "input_tx_uri": args.input_tx_uri,
                    "input_id_uri": args.input_id_uri,
                    "note": "Use --submit to create Azure ML pipeline run.",
                },
                indent=2,
            )
        )
        return

    print(
        json.dumps(
            submit_pipeline(
                tx_uri=args.input_tx_uri,
                id_uri=args.input_id_uri,
                experiment_name=args.experiment_name,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

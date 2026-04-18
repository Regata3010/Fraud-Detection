from __future__ import annotations

import argparse
import json
import os

from azure.ai.ml import Input, MLClient, command
from azure.ai.ml.dsl import pipeline
from azure.identity import DefaultAzureCredential


def get_ml_client() -> MLClient:
    subscription_id = os.environ.get("AZURE_SUBSCRIPTION_ID")
    resource_group = os.environ.get("AZURE_RESOURCE_GROUP", "fraud-detection-rg")
    workspace = os.environ.get("AZURE_ML_WORKSPACE", "fraud-ml-workspace")
    if not subscription_id:
        raise EnvironmentError("AZURE_SUBSCRIPTION_ID is required.")
    return MLClient(
        credential=DefaultAzureCredential(),
        subscription_id=subscription_id,
        resource_group_name=resource_group,
        workspace_name=workspace,
    )


def fraud_detection_pipeline(input_data: str):
    @pipeline(name="fraud_detection_pipeline")
    def _pipeline(raw_uri: str):
        raw_data_input = Input(type="uri_folder", path=raw_uri)
        processing_step = command(
            name="feature_engineering",
            display_name="Feature engineering",
            command=(
                "python pipelines/adf_etl.py --run-etl "
                "--tx-blob data/train_transaction.csv "
                "--identity-blob data/train_identity.csv "
                "--output-blob data/ieee_cis_features.parquet"
            ),
            inputs={"raw_data": raw_data_input},
            compute="fraud-compute",
            environment="fraud-env:1",
        )()

        training_step = command(
            name="train_model",
            display_name="Train ensemble",
            command="python scripts/train_phase1.py --input-path ${{inputs.processed_data}}",
            inputs={"processed_data": processing_step.outputs.get("output")},
            compute="fraud-compute",
            environment="fraud-env:1",
        )()

        evaluation_step = command(
            name="evaluate_model",
            display_name="Evaluate model",
            command="python src/models/evaluate.py",
            inputs={"model_artifacts": training_step.outputs.get("output")},
            compute="fraud-compute",
            environment="fraud-env:1",
        )()

        return {
            "model": training_step.outputs.get("output"),
            "metrics": evaluation_step.outputs.get("output"),
        }

    return _pipeline(raw_uri=input_data)


def submit_pipeline(input_data_uri: str, experiment_name: str = "fraud-detection") -> dict[str, str]:
    client = get_ml_client()
    job = fraud_detection_pipeline(input_data=input_data_uri)
    created = client.jobs.create_or_update(job, experiment_name=experiment_name)
    return {"job_name": created.name, "status": str(created.status)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Azure ML pipeline utility.")
    parser.add_argument("--input-data-uri", required=True)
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
                    "input_data_uri": args.input_data_uri,
                    "note": "Use --submit to create Azure ML pipeline run.",
                },
                indent=2,
            )
        )
        return

    print(
        json.dumps(
            submit_pipeline(
                input_data_uri=args.input_data_uri,
                experiment_name=args.experiment_name,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

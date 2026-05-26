from __future__ import annotations

import argparse
import io
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from azure.identity import DefaultAzureCredential
from azure.mgmt.datafactory import DataFactoryManagementClient
from azure.mgmt.datafactory.models import (
    PipelineResource,
    ScheduleTrigger,
    ScheduleTriggerRecurrence,
    TriggerPipelineReference,
    TriggerResource,
)
from azure.storage.blob import BlobServiceClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features.engineering import FraudFeatureEngineer


def _blob_client() -> BlobServiceClient:
    conn = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    if conn:
        return BlobServiceClient.from_connection_string(conn)

    account = os.environ.get("AZURE_STORAGE_ACCOUNT")
    if not account:
        raise EnvironmentError(
            "Set AZURE_STORAGE_ACCOUNT or AZURE_STORAGE_CONNECTION_STRING."
        )
    return BlobServiceClient(
        account_url=f"https://{account}.blob.core.windows.net",
        credential=DefaultAzureCredential(),
    )


def _download_csv(container: str, blob_name: str) -> pd.DataFrame:
    client = _blob_client()
    blob = client.get_blob_client(container=container, blob=blob_name)
    payload = blob.download_blob().readall()
    return pd.read_csv(io.BytesIO(payload))


def _upload_parquet(df: pd.DataFrame, container: str, blob_name: str) -> str:
    client = _blob_client()
    stream = io.BytesIO()
    df.to_parquet(stream, index=False)
    stream.seek(0)
    blob = client.get_blob_client(container=container, blob=blob_name)
    blob.upload_blob(stream, overwrite=True)
    return f"https://{client.account_name}.blob.core.windows.net/{container}/{blob_name}"


def _write_local_parquet(df: pd.DataFrame, path: str) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Pandas to_parquet can write to path-like objects
    df.to_parquet(path, index=False)
    return str(path.resolve())


def run_adf_etl(
    tx_blob: str = "data/train_transaction.csv",
    identity_blob: str = "data/train_identity.csv",
    tx_uri: str | None = None,
    identity_uri: str | None = None,
    output_blob: str = "data/ieee_cis_features.parquet",
    raw_container: str = "fraud-raw",
    processed_container: str = "fraud-processed",
) -> dict[str, str]:
    # Prefer direct URIs (SAS or https) if provided to avoid AAD/RBAC access issues
    if tx_uri and isinstance(tx_uri, str) and tx_uri.startswith("https://"):
        tx = pd.read_csv(tx_uri)
    else:
        tx = _download_csv(raw_container, tx_blob)

    if identity_uri and isinstance(identity_uri, str) and identity_uri.startswith("https://"):
        identity = pd.read_csv(identity_uri)
    else:
        identity = _download_csv(raw_container, identity_blob)

    merged = tx.merge(identity, on="TransactionID", how="left")
    y = merged["isFraud"] if "isFraud" in merged.columns else None
    X = merged.drop(columns=["isFraud"]) if "isFraud" in merged.columns else merged

    engineer = FraudFeatureEngineer()
    features = engineer.fit_transform(X, y)
    if y is not None:
        features["isFraud"] = y.values

    # If output_blob looks like a URL, return it directly (assume already cloud path)
    if isinstance(output_blob, str) and output_blob.startswith("https://"):
        uri = output_blob
    # If output_blob looks like a local filesystem path, write locally
    elif isinstance(output_blob, str) and (os.path.isabs(output_blob) or os.path.sep in output_blob or output_blob.startswith(".") or output_blob.startswith("~")):
        uri = _write_local_parquet(features, os.path.expanduser(output_blob))
    else:
        # treat as blob name under processed_container
        uri = _upload_parquet(features, processed_container, output_blob)

    return {"status": "ok", "rows": str(len(features)), "output_uri": uri}

def build_adf_pipeline(client: DataFactoryManagementClient, resource_group: str, factory_name: str) -> dict[str, str]:
    pipeline_name = "fraud-etl-pipeline"
    pipeline = PipelineResource(
        activities=[],
        parameters={"trigger_type": {"type": "String", "defaultValue": "on_demand"}},
        annotations=[
            "Execution logic is handled by pipelines/adf_etl.py runtime utility.",
            "ADF pipeline metadata retained for orchestration and scheduling.",
        ],
    )
    client.pipelines.create_or_update(resource_group, factory_name, pipeline_name, pipeline)
    return {"pipeline_name": pipeline_name, "status": "created_or_updated"}


def create_daily_trigger(
    client: DataFactoryManagementClient,
    resource_group: str,
    factory_name: str,
    pipeline_name: str,
    trigger_name: str = "fraud-etl-daily-trigger",
) -> dict[str, str]:
    recurrence = ScheduleTriggerRecurrence(
        frequency="Day",
        interval=1,
        start_time=datetime.now(timezone.utc),
        time_zone="UTC",
    )
    trigger = ScheduleTrigger(
        pipelines=[TriggerPipelineReference(pipeline_reference={"referenceName": pipeline_name, "type": "PipelineReference"})],
        recurrence=recurrence,
    )
    client.triggers.create_or_update(
        resource_group_name=resource_group,
        factory_name=factory_name,
        trigger_name=trigger_name,
        trigger=TriggerResource(properties=trigger),
    )
    return {"trigger_name": trigger_name, "status": "created_or_updated"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Azure Data Factory ETL utility.")
    parser.add_argument("--run-etl", action="store_true")
    parser.add_argument("--register-pipeline", action="store_true")
    parser.add_argument("--subscription-id", default=os.environ.get("AZURE_SUBSCRIPTION_ID"))
    parser.add_argument("--resource-group", default=os.environ.get("AZURE_RESOURCE_GROUP", "fraud-detection-rg"))
    parser.add_argument("--factory-name", default=os.environ.get("AZURE_DATA_FACTORY", "fraud-adf"))
    parser.add_argument("--tx-blob", default="data/train_transaction.csv")
    parser.add_argument("--identity-blob", default="data/train_identity.csv")
    parser.add_argument("--tx-uri", default=None)
    parser.add_argument("--identity-uri", default=None)
    parser.add_argument("--output-blob", default="data/ieee_cis_features.parquet")
    parser.add_argument("--raw-container", default="fraud-raw")
    parser.add_argument("--processed-container", default="fraud-processed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs: dict[str, object] = {}

    if args.run_etl:
        outputs["etl"] = run_adf_etl(
            tx_blob=args.tx_blob,
            identity_blob=args.identity_blob,
            tx_uri=args.tx_uri,
            identity_uri=args.identity_uri,
            output_blob=args.output_blob,
            raw_container=args.raw_container,
            processed_container=args.processed_container,
        )

    if args.register_pipeline:
        if not args.subscription_id:
            raise EnvironmentError("AZURE_SUBSCRIPTION_ID is required to register ADF pipeline.")
        client = DataFactoryManagementClient(DefaultAzureCredential(), args.subscription_id)
        pipe = build_adf_pipeline(
            client=client,
            resource_group=args.resource_group,
            factory_name=args.factory_name,
        )
        trigger = create_daily_trigger(
            client=client,
            resource_group=args.resource_group,
            factory_name=args.factory_name,
            pipeline_name=pipe["pipeline_name"],
        )
        outputs["pipeline"] = pipe
        outputs["trigger"] = trigger

    if not outputs:
        outputs["note"] = "No action selected. Use --run-etl and/or --register-pipeline."
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()

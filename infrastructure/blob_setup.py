from __future__ import annotations

import argparse
import os
from pathlib import Path

from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient

DEFAULT_CONTAINERS = ("fraud-raw", "fraud-processed", "fraud-artifacts")


def _blob_service_client() -> BlobServiceClient:
    connection_string = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    if connection_string:
        return BlobServiceClient.from_connection_string(connection_string)

    account = os.environ.get("AZURE_STORAGE_ACCOUNT")
    if not account:
        raise EnvironmentError(
            "Set AZURE_STORAGE_ACCOUNT or AZURE_STORAGE_CONNECTION_STRING."
        )
    account_url = f"https://{account}.blob.core.windows.net"
    return BlobServiceClient(account_url=account_url, credential=DefaultAzureCredential())


def setup_blob_storage(containers: tuple[str, ...] = DEFAULT_CONTAINERS) -> dict[str, str]:
    client = _blob_service_client()
    statuses: dict[str, str] = {}
    for container in containers:
        container_client = client.get_container_client(container)
        try:
            container_client.create_container()
            statuses[container] = "created"
        except Exception:
            statuses[container] = "exists"
    return statuses


def upload_raw_data(local_path: str, blob_name: str, container: str = "fraud-raw") -> str:
    client = _blob_service_client()
    container_client = client.get_container_client(container)
    with open(local_path, "rb") as handle:
        container_client.upload_blob(blob_name, handle, overwrite=True)
    return f"https://{client.account_name}.blob.core.windows.net/{container}/{blob_name}"


def upload_raw_csvs(transaction_csv: Path, identity_csv: Path) -> dict[str, str]:
    tx_url = upload_raw_data(str(transaction_csv), "data/train_transaction.csv", container="fraud-raw")
    id_url = upload_raw_data(str(identity_csv), "data/train_identity.csv", container="fraud-raw")
    return {"transaction_blob_url": tx_url, "identity_blob_url": id_url}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Azure Blob storage setup utility.")
    parser.add_argument("--setup-only", action="store_true")
    parser.add_argument("--transaction-csv", type=Path, default=None)
    parser.add_argument("--identity-csv", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    statuses = setup_blob_storage()
    print(statuses)

    if args.setup_only:
        return
    if args.transaction_csv and args.identity_csv:
        print(upload_raw_csvs(args.transaction_csv, args.identity_csv))


if __name__ == "__main__":
    main()

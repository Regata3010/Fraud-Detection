from __future__ import annotations

import argparse
import json
import os

from azure.identity import DefaultAzureCredential
from azure.mgmt.datafactory import DataFactoryManagementClient
from azure.mgmt.datafactory.models import Factory, IntegrationRuntimeResource


def setup_adf_factory(
    subscription_id: str,
    resource_group: str,
    factory_name: str = "fraud-adf",
    location: str = "eastus",
) -> dict[str, str]:
    client = DataFactoryManagementClient(DefaultAzureCredential(), subscription_id)
    factory = client.factories.create_or_update(
        resource_group_name=resource_group,
        factory_name=factory_name,
        factory=Factory(location=location),
    )
    return {"factory_name": factory.name, "location": factory.location, "status": "ready"}


def ensure_integration_runtime(
    subscription_id: str,
    resource_group: str,
    factory_name: str,
    runtime_name: str = "fraud-adf-ir",
) -> dict[str, str]:
    client = DataFactoryManagementClient(DefaultAzureCredential(), subscription_id)
    runtime = client.integration_runtimes.create_or_update(
        resource_group_name=resource_group,
        factory_name=factory_name,
        integration_runtime_name=runtime_name,
        integration_runtime=IntegrationRuntimeResource(properties={"type": "Managed"}),
    )
    return {"integration_runtime": runtime_name, "status": "ready", "type": "Managed"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Azure Data Factory setup utility.")
    parser.add_argument("--subscription-id", default=os.environ.get("AZURE_SUBSCRIPTION_ID"))
    parser.add_argument("--resource-group", default=os.environ.get("AZURE_RESOURCE_GROUP", "fraud-detection-rg"))
    parser.add_argument("--factory-name", default=os.environ.get("AZURE_DATA_FACTORY", "fraud-adf"))
    parser.add_argument("--location", default=os.environ.get("AZURE_LOCATION", "eastus"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.subscription_id:
        raise EnvironmentError("AZURE_SUBSCRIPTION_ID must be set or provided.")
    outputs = {
        "factory": setup_adf_factory(
            subscription_id=args.subscription_id,
            resource_group=args.resource_group,
            factory_name=args.factory_name,
            location=args.location,
        ),
        "integration_runtime": ensure_integration_runtime(
            subscription_id=args.subscription_id,
            resource_group=args.resource_group,
            factory_name=args.factory_name,
        ),
    }
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()

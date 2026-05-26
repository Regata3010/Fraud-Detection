import os
from pathlib import Path
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient

def load_env_manually():
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                key, value = line.split("=", 1)
                os.environ[key.strip()] = value.strip().strip('"')

def promote_latest_model():
    load_env_manually()
    
    subscription_id = os.environ.get("AZURE_SUBSCRIPTION_ID")
    resource_group = "regatasp"
    workspace = "fraud-ml"
    
    print(f"Connecting to Workspace: {workspace} in RG: {resource_group}")
    
    ml_client = MLClient(
        credential=DefaultAzureCredential(),
        subscription_id=subscription_id,
        resource_group_name=resource_group,
        workspace_name=workspace,
    )
    
    # List all jobs and filter manually to avoid SDK bug
    all_jobs = ml_client.jobs.list()
    
    completed_jobs = []
    count = 0
    max_to_check = 50
    
    print("Searching for latest completed job...")
    for job in all_jobs:
        if job.status == "Completed":
            completed_jobs.append(job)
            break
        count += 1
        if count >= max_to_check:
            break
    
    if not completed_jobs:
        print("No recently completed jobs found to promote.")
        return
    
    latest_job = completed_jobs[0]
    print(f"Promoting model from job: {latest_job.name}")
    
    # Download the artifact
    output_dir = Path("tmp/promoted_model")
    if output_dir.exists():
        import shutil
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        ml_client.jobs.download(name=latest_job.name, download_path=output_dir, output_name="trained_model")
    except Exception as e:
        print(f"Download failed: {e}")
        return
    
    # Locate the joblib file
    artifact_path = next(output_dir.rglob("ensemble.joblib"), None)
    
    if not artifact_path:
        print("Could not find ensemble.joblib in the downloaded artifacts.")
        return
    
    print(f"Found artifact at: {artifact_path}")
    
    # Upload to stable container
    conn_str = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    if not conn_str:
        print("AZURE_STORAGE_CONNECTION_STRING not found in environment or .env file.")
        return
        
    blob_service_client = BlobServiceClient.from_connection_string(conn_str)
    
    target_container = "fraud-artifacts"
    target_blob = "models/ensemble.joblib"
    
    blob_client = blob_service_client.get_blob_client(container=target_container, blob=target_blob)
    
    with open(artifact_path, "rb") as data:
        blob_client.upload_blob(data, overwrite=True)
        
    print(f"Successfully promoted model to {target_container}/{target_blob}")

if __name__ == "__main__":
    promote_latest_model()

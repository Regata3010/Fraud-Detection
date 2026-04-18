# Fraud Detection Pipeline (Azure + Datadog + DigitalOcean)

This repository keeps the local ML core unchanged and migrates the cloud layer from AWS to:
- **Azure** (Blob Storage, Data Factory, Azure ML, Azure Functions)
- **Datadog** (metrics, monitor, dashboard)
- **DigitalOcean** (DOKS inference deployment, managed PostgreSQL)

## Architecture

`Azure Blob (raw) -> ADF ETL -> Azure Blob (processed/parquet) -> Azure ML pipeline -> model artifact in Blob -> FastAPI inference on DOKS -> Datadog metrics/alerts -> Azure Function retraining trigger`

`DigitalOcean PostgreSQL` stores prediction logs, drift logs, and model version metadata.

## Repository layout

```text
src/
  features/
  models/
  drift/
  monitoring/datadog_metrics.py
pipelines/
  adf_etl.py
  azure_ml_pipeline.py
  azure_function_trigger.py
  synapse_analytics.py
infrastructure/
  blob_setup.py
  adf_setup.py
  datadog_setup.py
  digitalocean_setup.py
inference/
  app.py
  Dockerfile
  requirements.txt
kubernetes/
  deployment.yaml
  service.yaml
  hpa.yaml
  configmap.yaml
  deploy.py
configs/
scripts/
tests/
```

## Environment setup

1. Copy or edit `.env` values (already scaffolded and gitignored).
2. Install dependencies:

```bash
python scripts/bootstrap_env.py --install
```

3. Local ML baseline (unchanged):

```bash
python scripts/eda_phase1.py
python scripts/train_phase1.py
python scripts/run_phase1_benchmark.py
```

## Cloud setup flow

### 1. Azure Blob
```bash
python infrastructure/blob_setup.py --setup-only
```

### 2. Azure Data Factory
```bash
python infrastructure/adf_setup.py
python pipelines/adf_etl.py --register-pipeline
```

### 3. Datadog monitor/dashboard
```bash
python infrastructure/datadog_setup.py --webhook-url "$AZURE_FUNCTION_WEBHOOK_URL"
```

### 4. Azure ML pipeline
```bash
python pipelines/azure_ml_pipeline.py --input-data-uri "azureml://datastores/workspaceblobstore/paths/fraud-processed/data/" --submit
```

### 5. Inference service
```bash
docker build -t fraud-inference -f inference/Dockerfile .
kubectl apply -f kubernetes/configmap.yaml
python kubernetes/deploy.py
```

### 6. DigitalOcean PostgreSQL schema
```bash
python infrastructure/digitalocean_setup.py --db-url "$DO_DB_URL"
```

### 7. Azure Function trigger
Deploy `pipelines/azure_function_trigger.py` in your Azure Functions app and set Datadog webhook target to `/api/retrain`.

## Datadog metrics

The service publishes:
- `fraud.model.psi`
- `fraud.model.auc`, `fraud.model.recall`, `fraud.model.fpr`
- `fraud.inference.latency`
- `fraud.predictions.score`

## Kubernetes target

- Cluster: `fraud-inference-cluster`
- Nodes: `s-2vcpu-4gb` (2 minimum)
- HPA target: 70% CPU, 2-5 pods

## Tests

```bash
python -m unittest discover -s tests -v
```

# Fraud Detection Pipeline: Hybrid-Cloud Architecture

A production-grade, cross-cloud fraud detection system designed to train high-performance XGBoost ensembles on **Azure ML** and serve low-latency predictions on **DigitalOcean Kubernetes (DOKS)**, with full-stack observability via **Datadog**.

## 🏗️ Architecture

```mermaid
graph LR
    subgraph Azure [Azure Cloud - Training]
        A[Blob Storage Raw] --> B[ADF ETL]
        B --> C[Blob Storage Parquet]
        C --> D[Azure ML Pipeline]
        D --> E[Model Artifacts]
    end

    subgraph DigitalOcean [DigitalOcean - Inference]
        E -- Promotion --> F[FastAPI Inference Service]
        F --> G[DOKS Kubernetes Cluster]
        G --> H[(PostgreSQL Prediction Logs)]
    end

    subgraph Datadog [Observability]
        G -- Direct API --> I[Real-time Metrics Explorer]
        I -- Drift Alert --> J[Azure Function Retrainer]
        J -- Trigger --> D
    end
```

## 📊 Production Performance

* **Model Accuracy**: 0.944 Validation AUC
* **Inference Latency**: 135 ms (p99) on single-node basic infrastructure
* **Observability**: Real-time PSI monitoring across 59 distinct features via Datadog direct-API integration

## 🛠️ Critical Mathematical Fixes

Before migration, two core algorithmic bugs were identified and resolved to ensure production reliability:

1. **Data Leakage Prevention** — Refactored `FraudFeatureEngineer` to use fit-time stateful categorical encoding. This fixed a critical flaw where production frequencies were incorrectly calculated on single-row batches, ensuring 100% parity between training and inference.
2. **Infinite-Edge PSI Binning** — Updated the Population Stability Index (PSI) calculation to use `[-np.inf, np.inf]` edges. This captures 100% of out-of-range distribution shifts, providing a robust drift signal even during extreme market changes.

## 📁 Repository Layout

* `src/` — Core ML logic, drift detection, and observability clients
* `pipelines/` — Azure ML training DAGs and ADF orchestration
* `inference/` — FastAPI serving layer and Docker orchestration
* `kubernetes/` — DOKS deployment manifests and HPA configuration
* `sql/` — Production analytical queries for fraud rate and latency tracking
* `infrastructure/` — Terraform and Python helpers for cloud provisioning
* `scripts/` — Training, evaluation, drift experiments, model promotion, load tests

## 🚀 Cloud Setup Flow

### 1. Azure Infrastructure

```bash
# Provision storage and ADF
python infrastructure/blob_setup.py --setup-only
python infrastructure/adf_setup.py
python pipelines/adf_etl.py --register-pipeline
```

### 2. Azure ML Pipeline

```bash
# Submit training job to Azure compute
python pipelines/azure_ml_pipeline.py --submit
```

The 4-step DAG (feature engineering → train → ensemble → evaluate) runs on a managed Azure ML compute cluster, with MLflow tracking each component:

![Azure ML pipeline run — fraud_detection_pipeline, status: completed](docs/images/azure-ml-pipeline.png)

Trained artifacts are uploaded to the `fraud-artifacts` Blob Storage container, versioned and pulled at deploy time by `promote_model.py`:

![Azure Blob Storage container holding the versioned ensemble.joblib artifact](docs/images/azure-blob-model-artifact.png)

### 3. Inference Deployment (DigitalOcean)

```bash
# Promote best model from Azure ML to production container
python scripts/promote_model.py

# Build inference container
docker build --platform linux/amd64 -t fraud-inference -f inference/Dockerfile .

# Deploy to DOKS
python kubernetes/deploy.py
```

The FastAPI inference service runs on a managed DigitalOcean Kubernetes cluster with prediction logs written to a managed PostgreSQL instance:

![DigitalOcean Kubernetes cluster overview — node pool, VPC, control plane](docs/images/do-kubernetes-cluster.png)

## 📡 Observability

All inference metrics — request latency, fraud rate, feature-level PSI — are pushed to Datadog via the direct API integration in `src/monitoring/datadog_metrics.py`:

![Datadog Metrics Explorer — fraud.model.* time series across the production window](docs/images/datadog-metrics-explorer.png)

The PSI metric is tagged per-feature (59 active features) and per-host, enabling drift alerts to fire only when shift concentrates on important inputs rather than triggering on global noise:

![Datadog summary for fraud.model.psi — 59 tags, per-feature breakdown](docs/images/datadog-psi-metric.png)

When PSI breaches threshold on a critical feature, Datadog calls an Azure Function webhook (`pipelines/azure_function_trigger.py`) which re-submits the Azure ML pipeline to retrain.

## 🧪 Testing

```bash
# Run full unit test suite
python -m pytest tests
```

Load tests live in `scripts/locustfile.py`; offline evaluation in `scripts/evaluate_model.py`; synthetic drift scenarios in `scripts/run_drift_experiments.py`.

---

**Project Status: PRODUCTION READY**

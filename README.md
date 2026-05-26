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
        E -- Promotion -- > F[FastAPI Inference Service]
        F --> G[DOKS Kubernetes Cluster]
        G --> H[(PostgreSQL Prediction Logs)]
    end

    subgraph Datadog [Observability]
        G -- Direct API -- > I[Real-time Metrics Explorer]
        I -- Drift Alert -- > J[Azure Function Retrainer]
        J -- Trigger -- > D
    end
```

## 🛠️ Critical Mathematical Fixes

Before migration, two core algorithmic bugs were identified and resolved to ensure production reliability:
1.  **Data Leakage Prevention**: Refactored `FraudFeatureEngineer` to use fit-time stateful categorical encoding. This fixed a critical flaw where production frequencies were incorrectly calculated on single-row batches, ensuring 100% parity between training and inference.
2.  **Infinite-Edge PSI Binning**: Updated the Population Stability Index (PSI) calculation to use `[-np.inf, np.inf]` edges. This captures 100% of out-of-range distribution shifts, providing a robust drift signal even during extreme market changes.

## 📊 Production Performance
*   **Model Accuracy**: 0.944 Validation AUC.
*   **Inference Latency**: 135ms (p99) on single-node basic infrastructure.
*   **Observability**: Real-time PSI monitoring across 59 distinct features via Datadog direct-API integration.

## 📁 Repository Layout
*   `src/`: Core ML logic, drift detection, and observability clients.
*   `pipelines/`: Azure ML training DAGs and ADF orchestration.
*   `inference/`: FastAPI serving layer and Docker orchestration.
*   `kubernetes/`: DOKS deployment manifests and HPA configuration.
*   `sql/`: Production analytical queries for fraud rate and latency tracking.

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

### 3. Inference Deployment (DigitalOcean)
```bash
# Build and promote model
python scripts/promote_model.py
docker build --platform linux/amd64 -t fraud-inference -f inference/Dockerfile .
# Deploy to K8s
python kubernetes/deploy.py
```

## 🧪 Testing
```bash
# Run full unit test suite
python -m pytest tests
```

---
**Project Status: PRODUCTION READY**

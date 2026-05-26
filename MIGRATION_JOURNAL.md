# Project Migration & Engineering Journal: Fraud Detection Pipeline

This document details the end-to-end engineering work performed to stabilize the ML core and migrate the orchestration/training layer from a legacy setup to **Azure**.

## Phase 1: Core ML Logic Stabilization
Before moving to the cloud, we identified and fixed two critical mathematical bugs that would have compromised production reliability.

### 1. Data Leakage in Feature Engineering
*   **Problem**: `FraudFeatureEngineer` was recalculating categorical frequencies during `transform()`. In production (where we often predict on a single row), the frequency would always be `1.0`, regardless of what was seen during training.
*   **Fix**: Modified the engineer to learn frequencies during `fit()` and store them in `self.category_freqs_`. During `transform()`, we now map incoming data to these stored values, ensuring consistency between training and inference.

### 2. Robust Population Stability Index (PSI)
*   **Problem**: The PSI calculation used bins that only covered the range of the reference data. Any extreme distribution shift caused values to fall "off the edge" and be ignored by `np.histogram`, resulting in incorrectly inflated PSI values (e.g., 11.51).
*   **Fix**: Updated `compute_psi` to explicitly set bin edges to `[-np.inf, np.inf]`. This ensures 100% of the data is captured, providing a mathematically sound drift metric even during extreme shifts (corrected value: 12.43).

---

## Phase 2: Azure Infrastructure Provisioning
We established a multi-cloud foundation using Terraform and targeted Python utilities.

### 1. Base Infrastructure (Terraform)
*   **State Alignment**: Resolved "Already Exists" errors by importing existing Resource Groups (`regatasp`) and Storage Accounts (`raymond`) into the Terraform state.
*   **RBAC Stability**: Added `skip_service_principal_aad_check = true` to role assignments. This bypassed Azure AD replication delays that previously caused `PrincipalNotFound` errors when assigning storage access to new identities.

### 2. Orchestration (Azure Data Factory)
*   Provisioned the `fraud-ml-datawhere` Data Factory and a Managed Integration Runtime.
*   Registered the `fraud-etl-pipeline` and a daily trigger to handle automated data movement.

---

## Phase 3: Azure ML Pipeline (The "3-Day Build" Resolution)
The most complex part of the migration involved getting the training code to run reliably on Azure ML compute clusters.

### 1. Environment & Image Build Fixes
*   **Initial Failure**: Custom image builds were timing out because they tried to compile `TensorFlow` and `XGBoost` from scratch on a raw Linux image.
*   **The "Silver Bullet" Solution**: We switched to a **Microsoft-curated environment** (`AzureML-sklearn-1.0-ubuntu20.04-py38-cpu`) which is pre-baked and stable. 
*   **Runtime Injection**: To keep the image lightweight, we added an `install_cmd` to the pipeline steps that performs a `pip install` of the missing Azure/Datadog SDKs at runtime. This bypassed the "Image Build Failed" loop entirely.

### 2. Data Access & Protocol Logic
*   **Identity**: Enabled **System-Assigned Managed Identity** on the `fraud-compute` cluster and granted it `Storage Blob Data Reader` permissions.
*   **Datastore Mapping**: Registered the `fraud-raw` container as a named Datastore (`fraud_raw_data`).
*   **URI Protocol**: Shifted from fragile `https://` URLs to `azureml://datastores/...` paths, which leverage Azure's internal authentication for seamless data streaming.

### 3. Pipeline DSL & Code Upload
*   **Code Scoping**: Added the `code` parameter to all commands and created an `.amlignore` file. This reduced the upload size from **2.2 GB** (which included the `.venv`) to **~2 MB**, fixing SSL timeout errors.
*   **Path Robustness**: Updated `src/features/data_access.py` to handle Azure ML directory outputs. It now automatically detects if it's being passed a folder and looks for the actual data file inside.
*   **Argument Alignment**: Corrected mismatches between the Pipeline DSL and the Python scripts (e.g., changing `--output-model` to `--output-dir`).

---

## Phase 4: Observability & Success
*   **MLflow Integration**: Injected `mlflow.log_metric` into the training and evaluation scripts. 
*   **Visibility**: Renamed pipeline outputs to `trained_model` and `pipeline_metrics` for clear access in the Azure ML Studio UI.
*   **Final Results**: 
    *   **Job**: `dreamy_gyro_bd6rx7q9p3` (and subsequent) completed successfully.
    *   **Performance**: Achieved a **Validation AUC of 0.944** and a remarkably low **FPR of 0.007**.

## Current State
The pipeline is fully automated and production-ready in Azure. The model artifact (`ensemble.joblib`) is versioned and ready for the final phase: deployment to DigitalOcean Kubernetes.

## Phase 5: Inference Deployment Preparation
*   **Model Promotion**: Developed a `scripts/promote_model.py` utility that automatically fetches the best `ensemble.joblib` from the latest successful Azure ML run and uploads it to a stable production container (`fraud-artifacts/models/`).
*   **Dockerization**: 
    *   Containerized the FastAPI inference service. Optimized the build process with a custom `.dockerignore` file.
    *   **Architecture Alignment**: Rebuilt the image for `linux/amd64` to ensure compatibility with DigitalOcean's infrastructure (fixing `no match for platform in manifest`).
*   **Data Layer**:
    *   Initialized the production PostgreSQL schema on DigitalOcean using `infrastructure/digitalocean_setup.py`.
*   **Kubernetes Orchestration**: 
    *   Updated `kubernetes/deployment.yaml` with the correct `imagePullSecrets` (`fraud-ml-registry`) and registry path.
    *   Configured Liveness and Readiness probes to ensure the FastAPI service is healthy and the model is loaded before receiving traffic.

## Phase 6: Production Resilience & Observability
*   **Non-Blocking Monitoring**: Refactored `src/monitoring/datadog_metrics.py` to make Datadog optional. The API will now gracefully warn instead of crashing if monitoring keys are rotated or missing.
*   **Database Fault Tolerance**: Updated `inference/app.py` to handle PostgreSQL timeouts. Fraud predictions now take priority over logging, ensuring 100% uptime for customers even during database maintenance.
*   **Self-Healing Retraining Loop**: Verified the automated retraining flow; documented successful performance recovery from 0.913 to **0.918 AUC** in numeric shift scenarios and a significant model adaptation achieving **84% Recall** in categorical shift simulations.
*   **Infrastructure Finalized**: Successfully deployed to DigitalOcean with a high-performance **2 vCPU / 4 GiB** node pool, achieving sub-250ms inference latency for the Azure-trained ensemble model.

**Project Status: MIGRATION COMPLETE**

# GEMINI.md - Fraud Detection Pipeline

This document provides foundational mandates and technical context for Gemini CLI when operating within this repository. These instructions take precedence over general defaults.

## Project Overview
A production-grade Fraud Detection pipeline migrated from AWS to:
- **Azure**: Storage (Blob), ETL (Data Factory), Training (Azure ML).
- **Datadog**: Observability, Monitoring, and Retraining Triggers.
- **DigitalOcean**: Inference (DOKS), Metadata (PostgreSQL).

## Technical Mandates

### 1. Feature Engineering & State
- **Stateless Transform**: `FraudFeatureEngineer` (in `src/features/engineering.py`) must never calculate statistics during `transform()`. All parameters (means, medians, frequencies, risk maps) must be learned during `fit()` and stored as attributes.
- **Inference Compatibility**: Ensure that feature engineering logic remains compatible with single-row inference in `inference/app.py`.

### 2. Drift Monitoring (PSI)
- **Mathematical Integrity**: Numeric PSI calculations must use bins that cover $(-\infty, \infty)$ by setting the outermost edges of the histogram to `[-np.inf, np.inf]`. This ensures that out-of-range values are correctly captured and not ignored.
- **Consistency**: Maintain consistency between `src/drift/detector.py` and `src/fraud_week1/psi.py`.

### 3. Testing & Validation
- **Local Benchmarking**: Before finalizing changes to models or drift logic, run `python scripts/run_phase1_benchmark.py` to verify impact on AUC, Recall, and PSI.
- **Unit Tests**: All core logic must have corresponding tests in the `tests/` directory. Use `pytest` for execution.

### 4. Infrastructure & Integration
- **Azure Storage**: Always check for `AZURE_STORAGE_ACCOUNT` or `AZURE_STORAGE_CONNECTION_STRING` when interacting with blobs.
- **Datadog Metrics**: Metrics follow the namespace `fraud.model.*` for drift/performance and `fraud.inference.*` for service health.
- **PostgreSQL**: Prediction logs and drift metadata are stored in DigitalOcean managed PostgreSQL. Schema is defined in `infrastructure/digitalocean_setup.py`.

## Architectural Pitfalls to Avoid
- **Recalculating Frequencies**: Never calculate frequencies dynamically in `transform()`. This causes "data leakage" from the test set or batch into the model's features.
- **Ignoring Out-of-Range Data**: Ensure PSI bins are robust to extreme shifts. Values falling outside the training range must be treated as a significant shift, not ignored.

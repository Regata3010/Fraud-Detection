from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg2
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Add SRC_DIR to sys.path to ensure imports work in all environments
CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR / "src"
if not SRC_DIR.exists():
    # If we are in the root /app/ inside Docker
    SRC_DIR = Path("/app/src")

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
    sys.path.insert(0, str(SRC_DIR.parent))

from models.predict import load_artifacts, predict_scores
from monitoring.datadog_metrics import publish_inference_metrics


class PredictionRequest(BaseModel):
    transaction_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    features: dict[str, Any]


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    prediction: bool
    latency_ms: float
    model_version: str


app = FastAPI(title="Fraud Detection Inference API")
ARTIFACTS: dict[str, Any] | None = None
MODEL_VERSION = os.environ.get("MODEL_VERSION", "1.0.0")


def _blob_client() -> BlobServiceClient:
    conn = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    if conn:
        return BlobServiceClient.from_connection_string(conn)
    account = os.environ.get("AZURE_STORAGE_ACCOUNT")
    if not account:
        raise EnvironmentError(
            "Set AZURE_STORAGE_CONNECTION_STRING or AZURE_STORAGE_ACCOUNT for model loading."
        )
    return BlobServiceClient(
        account_url=f"https://{account}.blob.core.windows.net",
        credential=DefaultAzureCredential(),
    )


def _download_model_artifact() -> Path:
    container = os.environ.get("MODEL_CONTAINER", "fraud-artifacts")
    blob_name = os.environ.get("MODEL_BLOB_NAME", "models/ensemble.joblib")
    client = _blob_client()
    blob = client.get_blob_client(container=container, blob=blob_name)
    output_dir = Path("/tmp/fraud-model")
    output_dir.mkdir(parents=True, exist_ok=True)
    local_file = output_dir / "ensemble.joblib"
    payload = blob.download_blob().readall()
    local_file.write_bytes(payload)
    return output_dir


def _db_conn():
    url = os.environ.get("DO_DB_URL")
    if not url:
        raise EnvironmentError("DO_DB_URL must be set for prediction logging.")
    return psycopg2.connect(url)


def _log_prediction(
    transaction_id: str,
    fraud_probability: float,
    prediction: bool,
    latency_ms: float,
    model_version: str,
) -> None:
    query = """
    INSERT INTO predictions (transaction_id, fraud_probability, prediction, latency_ms, model_version)
    VALUES (%s, %s, %s, %s, %s)
    """
    try:
        with _db_conn() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    query,
                    (transaction_id, fraud_probability, prediction, latency_ms, model_version),
                )
            conn.commit()
    except Exception as e:
        print(f"WARNING: Database logging failed: {e}")


@app.on_event("startup")
def startup_event() -> None:
    global ARTIFACTS
    model_dir = _download_model_artifact()
    ARTIFACTS = load_artifacts(model_dir)


@app.get("/health")
def health() -> dict[str, str]:
    if ARTIFACTS is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    if ARTIFACTS is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    start = time.perf_counter()
    frame = pd.DataFrame([payload.features])
    scores = predict_scores(frame, ARTIFACTS)
    fraud_probability = float(scores[0])
    prediction = bool(fraud_probability >= 0.5)
    latency_ms = float((time.perf_counter() - start) * 1000.0)

    publish_inference_metrics(latency_ms=latency_ms, fraud_prob=fraud_probability)
    _log_prediction(
        transaction_id=payload.transaction_id,
        fraud_probability=fraud_probability,
        prediction=prediction,
        latency_ms=latency_ms,
        model_version=MODEL_VERSION,
    )

    return PredictionResponse(
        transaction_id=payload.transaction_id,
        fraud_probability=fraud_probability,
        prediction=prediction,
        latency_ms=latency_ms,
        model_version=MODEL_VERSION,
    )


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Fraud detection inference service"}


def _debug_payload() -> str:
    sample = PredictionRequest(features={"TransactionAmt": 100.0, "card1": 1111})
    return json.dumps(sample.model_dump(), indent=2)


if __name__ == "__main__":
    print(_debug_payload())

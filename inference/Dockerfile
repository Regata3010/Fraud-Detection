FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Install web & utils (Small layer)
RUN pip install --no-cache-dir "fastapi>=0.104.0,<1.0.0" "uvicorn>=0.24.0,<1.0.0" "pydantic>=2.5.0,<3.0.0" "joblib>=1.3.0,<2.0.0" "PyYAML>=6.0.0,<7.0.0"

# Install Data science libs individually to keep layers small
RUN pip install --no-cache-dir "numpy>=1.24.0,<3.0.0"
RUN pip install --no-cache-dir "pandas>=2.0.0,<3.0.0"

# Install ML libs individually (These were the big ones causing timeouts)
RUN pip install --no-cache-dir "scikit-learn>=1.3.0,<2.0.0"
RUN pip install --no-cache-dir "xgboost>=2.0.0,<3.0.0"

# Install Cloud SDKs
RUN pip install --no-cache-dir "azure-storage-blob>=12.19.0,<13.0.0" "azure-identity>=1.15.0,<2.0.0" "datadog>=0.47.0,<1.0.0" "psycopg2-binary>=2.9.9,<3.0.0"

# Move EVERYTHING to /app root so imports are easy
COPY src/ /app/
COPY inference/app.py /app/
COPY configs/ /app/configs/

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

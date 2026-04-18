FROM python:3.11-slim

WORKDIR /app

COPY inference/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY src/ /app/src/
COPY inference/app.py /app/app.py
COPY configs/ /app/configs/

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

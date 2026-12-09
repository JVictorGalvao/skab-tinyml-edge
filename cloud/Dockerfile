FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    PORT=8080

WORKDIR /app

COPY cloud/requirements-cloud.txt ./requirements-cloud.txt
RUN pip install --no-cache-dir -r requirements-cloud.txt

COPY cloud ./cloud
COPY artifacts/teacher_warmup_100/teacher.keras ./artifacts/teacher_warmup_100/teacher.keras
COPY artifacts/teacher_warmup_100/threshold.json ./artifacts/teacher_warmup_100/threshold.json
COPY data/processed/warmup_100/normalization.json ./data/processed/warmup_100/normalization.json

EXPOSE 8080

CMD ["sh", "-c", "uvicorn cloud.app:app --host 0.0.0.0 --port ${PORT:-8080}"]

# Python 3.11 runtime for FastAPI scoring service and Evidently AI drift worker
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_HTTP_TIMEOUT=300 \
    UV_CONCURRENT_DOWNLOADS=8

# libgomp1 is required by LightGBM and XGBoost on Debian slim images
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --default-timeout=120 --retries 5 uv

WORKDIR /app

COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_HTTP_RETRIES=10 UV_CONCURRENT_DOWNLOADS=4 uv pip install --system -r requirements.txt

COPY pyproject.toml ./
COPY src ./src
COPY scripts ./scripts

RUN mkdir -p /app/artifacts

EXPOSE 8000 8001

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]


FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV RETAIL_FORECAST_ARTIFACT_DIR=/app/artifacts

WORKDIR /app

# Install OpenMP runtime required by XGBoost.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy project metadata and source code.
COPY pyproject.toml README.md ./
COPY src ./src

# Install the application and dependencies.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

# Create a non-root user.
RUN useradd --create-home --shell /usr/sbin/nologin appuser

# Copy the model and inference metadata.
COPY --chown=appuser:appuser artifacts/retail_demand_xgboost_v3.json /app/artifacts/retail_demand_xgboost_v3.json
COPY --chown=appuser:appuser artifacts/category_vocabularies.json /app/artifacts/category_vocabularies.json
COPY --chown=appuser:appuser artifacts/model_metadata.json /app/artifacts/model_metadata.json

USER appuser

EXPOSE 8000

# Check API health from inside the container.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "retail_forecasting.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

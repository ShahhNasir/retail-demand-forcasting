# Retail Demand Forecasting

**A machine-learning system for weekly retail demand forecasting using XGBoost, time-series feature engineering, FastAPI, and Docker.**

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED.svg)](https://www.docker.com/)
[![Tests](https://img.shields.io/badge/Tests-46%20passed-success.svg)](#testing-and-code-quality)

---

## Overview

Retail businesses need reliable demand forecasts to support inventory planning, replenishment decisions, and operational efficiency.

This project develops a weekly retail demand forecasting system using the **M5 Walmart Sales dataset**. It combines historical sales, calendar information, pricing data, and demand-pattern features to predict future product-store demand.

The forecasting pipeline uses XGBoost and compares its performance against statistical baseline approaches. The trained model is exposed through a REST API built with FastAPI and packaged into a Docker container for reproducible local execution.

The project emphasizes:

- Time-aware feature engineering.
- Prevention of target leakage.
- Temporal model evaluation.
- Demand intermittency analysis.
- Reproducible model inference.
- API input validation.
- Automated testing.
- Containerized execution.

### Key Results

| Metric | Result |
|---|---:|
| Forecasting model | XGBoost v3 |
| Model version | 3.0 |
| Evaluation WAPE | **41.09%** |
| Evaluation MAE | **3.975** |
| Model features | 33 |
| Training weeks | 248 |
| Early-stopping weeks | 4 |
| Evaluation weeks | 8 |
| Information delay | 4 weeks |

The model achieved a WAPE improvement over the lag-4 baseline on the evaluated period.

> **Evaluation note:** The reported results come from a retrospective rolling-origin temporal holdout. The eight evaluation weeks had been inspected during earlier model experimentation, so this is not a pristine, untouched test set.

---

## System Architecture

The application separates data preparation, model development, inference, and API serving.

```mermaid
flowchart TD
    A[M5 Sales Data] --> B[Data Validation]
    C[Calendar Data] --> B
    D[Pricing Data] --> B

    B --> E[Weekly Sales Dataset]
    E --> F[Feature Engineering]
    F --> G[Temporal Dataset]

    G --> H[XGBoost Training]
    H --> I[Model Evaluation]
    I --> J[Model Artifacts]

    J --> K[Inference Pipeline]
    K --> L[FastAPI Application]
    L --> M[Prediction Response]

    L --> N[Docker Container]
```

### Main Components

| Component | Responsibility |
|---|---|
| Data pipeline | Validates and transforms raw M5 data |
| Feature engineering | Creates historical demand, calendar, price, and intermittency features |
| Training pipeline | Trains and evaluates XGBoost models |
| Model artifacts | Stores the trained model and categorical vocabularies |
| Inference pipeline | Loads artifacts and generates predictions |
| FastAPI | Exposes prediction and model information endpoints |
| Docker | Packages the application for consistent execution |

---

## Dataset

The project uses the **M5 Forecasting dataset**, which contains hierarchical Walmart retail sales information.

### Dataset characteristics

| Attribute | Value |
|---|---:|
| Product-store time series | 30,490 |
| Daily sales observations | 1,913 days |
| Complete weekly periods | 273 |
| Original sales total | 65,695,409 |
| Weekly aggregation total | 65,695,409 |

Daily sales were aggregated into calendar-aligned weekly observations.

Data integrity checks verified that the original daily sales total and aggregated weekly sales total matched exactly.

One incomplete calendar week was excluded from target evaluation.

### Data sources

- Historical product-store sales.
- Calendar and event information.
- Weekly product-store pricing.
- Product, department, category, store, and state identifiers.

Raw dataset files are not included in this repository.

---

## Feature Engineering

The forecasting pipeline uses **33 model features** consisting of five categorical features and 28 numerical features.

### 1. Historical demand features

Historical sales are used to capture demand trends and recurring patterns.

| Feature | Description |
|---|---|
| `lag_4` | Sales four weeks before the target |
| `lag_5` | Sales five weeks before the target |
| `lag_8` | Sales eight weeks before the target |
| `lag_13` | Sales thirteen weeks before the target |
| `rolling_mean_4` | Mean demand over the four-week historical window |
| `rolling_std_4` | Standard deviation over the four-week window |
| `rolling_max_4` | Maximum demand over the four-week window |
| `rolling_mean_8` | Mean demand over the eight-week window |

### 2. Calendar features

Calendar features capture seasonal and event-related demand patterns.

Examples include:

- Month, quarter, and year.
- ISO week.
- Event-day counts.
- Event counts.
- SNAP-related calendar indicators.
- Week start and end dates.

### 3. Pricing features

Pricing information is incorporated through historical price observations.

Features include:

- `price_lag_4w`
- `price_lag_8w`
- `price_available_at_cutoff`
- `price_available_8w`
- `price_change_pct`

Missing historical price information is not blindly forward-filled or replaced with fabricated values.

### 4. Demand intermittency features

A second feature-engineering iteration introduced additional features to capture sparse and intermittent demand.

| Feature | Purpose |
|---|---|
| `recent_nonzero_rate` | Frequency of nonzero historical demand |
| `recent_mean_positive_demand` | Average demand during nonzero periods |
| `weeks_since_last_sale` | Time since the last observed sale |
| `recent_mean_demand` | Recent average demand |
| `demand_history_weeks` | Available historical demand length |

These features are calculated using historical information available at the prediction cutoff.

### Leakage Prevention

A four-week information delay is applied to historical demand and pricing inputs.

The target sales value is kept separate from model inputs.

Identifiers, target positions, and target-week metadata are excluded from the predictive feature matrix.

The design aims to ensure that each forecast uses only information permitted by its historical cutoff.

---

## Model Development

Multiple forecasting approaches were evaluated.

### Baseline models

Two baseline strategies were implemented:

1. **Lag-4 baseline:** Uses demand from the latest available historical week.
2. **Seasonal naive baseline:** Uses demand from the corresponding period 52 weeks earlier.

### XGBoost models

The project progressed through multiple model iterations.

| Model | Features | WAPE | MAE |
|---|---:|---:|---:|
| Lag-4 baseline | — | 46.7988% | — |
| Seasonal naive | — | 64.1853% | — |
| XGBoost v2 | 28 | 41.3712% | 4.0023 |
| XGBoost v3 | 33 | **41.0856%** | **3.9747** |

XGBoost v3 incorporates demand intermittency features and is the current provisional champion.

### Training configuration

The temporal training strategy uses:

| Partition | Weekly positions | Weeks |
|---|---|---:|
| Model fitting | 13–260 | 248 |
| Early stopping | 261–264 | 4 |
| Final evaluation | 265–272 | 8 |

Selected XGBoost parameters:

- Learning rate: `0.05`
- Maximum tree depth: `8`
- Estimators: `1200`
- Minimum child weight: `10`
- Subsample: `0.8`
- Column sample by tree: `0.8`
- L1 regularization: `0.1`
- L2 regularization: `5`
- Evaluation metric: `MAE`
- Tree method: `hist`

The selected best iteration for v3 was **153**.

### Evaluation metrics

**Weighted Absolute Percentage Error (WAPE)**

\[
WAPE =
\frac{\sum |Actual-Predicted|}
{\sum |Actual|}
\times 100
\]

WAPE measures total absolute forecast error relative to total actual demand.

**Mean Absolute Error (MAE)**

\[
MAE =
\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|
\]

MAE measures the average absolute difference between actual and predicted demand.

### Error analysis

The project also examines model performance across:

- Individual evaluation weeks.
- Product departments.
- Product categories.
- Stores.
- Zero-demand and positive-demand observations.

The analysis identified intermittent-demand errors and underforecasting patterns as areas requiring further improvement.

The v3 feature iteration produced a modest improvement over v2. The result should not be interpreted as statistically conclusive because the evaluation window is limited.

---

## API

The trained forecasting model is exposed through a REST API built with FastAPI.

### Available endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Application and model health |
| GET | `/model-info` | Model metadata and evaluation information |
| POST | `/predict` | Generate demand predictions |
| GET | `/docs` | Interactive Swagger documentation |

### Example prediction request

The prediction endpoint accepts a batch of product-store feature records.

```json
[
  {
    "item_id": "HOBBIES_1_001",
    "dept_id": "HOBBIES_1",
    "cat_id": "HOBBIES",
    "store_id": "CA_1",
    "state_id": "CA",
    "lag_4": 5.0,
    "lag_5": 4.0,
    "lag_8": 6.0,
    "lag_13": 3.0
  }
]
```

**Note:** This is an abbreviated illustration, not a complete valid request. The API requires all model feature fields defined in the request schema.

### Example prediction response

```json
[
  {
    "item_id": "HOBBIES_1_001",
    "store_id": "CA_1",
    "target_week": null,
    "predicted_demand": 4.6426587,
    "model_version": "3.0"
  }
]
```

Predictions are returned as nonnegative demand estimates.

The inference pipeline uses the categorical vocabularies saved during model training to maintain consistent category handling.

Unknown categorical values are rejected rather than silently mapped to arbitrary categories.

---

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python 3.12 |
| Data processing | Pandas, NumPy, PyArrow |
| Machine learning | XGBoost |
| Backend | FastAPI |
| Validation | Pydantic |
| Testing | Pytest |
| Code quality | Ruff |
| Model persistence | XGBoost JSON |
| API server | Uvicorn |
| Containerization | Docker, Docker Compose |
| Version control | Git, GitHub |

---

## Project Structure

```text
retail-demand-forecasting/
│
├── artifacts/
│   ├── retail_demand_xgboost_v3.json
│   ├── category_vocabularies.json
│   └── model_metadata.json
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   ├── architecture.md
│   ├── model_evaluation.md
│   └── decisions/
│       └── feature_engineering.md
│
├── scripts/
│   ├── build_weekly_dataset.py
│   ├── build_full_dataset.py
│   ├── evaluate_baselines.py
│   ├── train_xgboost.py
│   ├── analyze_forecast_errors.py
│   └── export_category_vocabularies.py
│
├── src/
│   └── retail_forecasting/
│       ├── api/
│       │   ├── app.py
│       │   └── schemas.py
│       │
│       ├── data/
│       ├── features/
│       └── inference/
│           └── predictor.py
│
├── tests/
│   ├── unit/
│   └── integration/
│
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
├── pyproject.toml
└── README.md
```

*The tree highlights the principal project components rather than every supporting script and test file.*

---

## Getting Started

### Prerequisites

- Python 3.12
- Git
- Docker Desktop (for containerized execution)

### 1. Clone the repository

```cmd
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_DIRECTORY>
```

Replace the placeholders with your actual GitHub repository URL and directory name.

### 2. Create a virtual environment

```cmd
python -m venv .venv
```

Activate it:

```cmd
.venv\Scripts\activate
```

### 3. Install dependencies

```cmd
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### 4. Start the API

```cmd
uvicorn retail_forecasting.api.app:app --reload
```

The local API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

The local inference setup requires the trained model, category vocabulary, and metadata artifacts in the repository's `artifacts/` directory.

---

## Docker Deployment

The project includes Docker and Docker Compose configuration to run the API in a reproducible containerized environment.

### Build the Docker image

```cmd
docker compose build
```

### Start the container

```cmd
docker compose up -d
```

### Verify container status

```cmd
docker compose ps
```

### View application logs

```cmd
docker compose logs -f
```

### Access the API

The configured host-to-container port mapping is `8001:8000`.

| Resource | URL |
|---|---|
| Health check | http://localhost:8001/health |
| Model information | http://localhost:8001/model-info |
| Swagger documentation | http://localhost:8001/docs |

### Stop the application

```cmd
docker compose down
```

### Container design

The Docker setup includes:

- Python 3.12 slim base image.
- Installed application dependencies.
- XGBoost model and category vocabulary artifacts.
- Non-root application user.
- Container health check.
- Uvicorn API server.
- Docker Compose service configuration.

The containerized API was successfully started and tested locally, including a real prediction request.

**Deployment scope:** Dockerized local execution has been verified. Public cloud deployment has not yet been completed.

---

## Testing and Code Quality

The project uses Pytest for automated testing and Ruff for linting.

### Run the test suite

```cmd
pytest -q
```

**Previously verified test result:**

```text
46 passed
```

### Run lint checks

```cmd
ruff check .
```

### Check patch formatting

```cmd
git diff --check
```

The test suite covers model inference, categorical vocabulary validation, API behavior, request validation, and other application components.

---

## Engineering Decisions

Some important implementation decisions include:

1. **Temporal evaluation:** Training and evaluation data are separated chronologically rather than randomly.
2. **Information delay:** Historical features use a four-week information delay.
3. **No fabricated prices:** Missing historical prices are not blindly forward-filled.
4. **Category consistency:** Training categorical vocabularies are persisted and reused during inference.
5. **Target isolation:** The target sales column is not passed into the model as an input feature.
6. **Deterministic matching of inputs:** API requests are validated before model inference.
7. **Container security:** The application runs as a non-root user inside Docker.

---

## Documentation

Detailed technical documentation is available in the `docs/` directory.

| Document | Description |
|---|---|
| [System Architecture](docs/architecture.md) | System components, data flow, inference and API architecture |
| [Feature Engineering](docs/decisions/feature_engineering.md) | Demand, calendar, pricing and intermittency feature design |
| [Model Evaluation](docs/model_evaluation.md) | Baselines, temporal evaluation, metrics and error analysis |

---

## Limitations and Future Improvements

The current implementation is a locally validated forecasting MVP. It is not yet a fully deployed enterprise production system.

Potential next improvements include:

- Evaluate on a larger, untouched future time window.
- Improve intermittent and zero-demand forecasting.
- Investigate forecast bias and department-level performance.
- Add batch-size limits and API authentication.
- Introduce structured application logging and monitoring.
- Add model version management and automated retraining.
- Deploy the API to a cloud environment.
- Integrate predictions with a live inventory planning workflow.

---

## Conclusion

This project demonstrates an end-to-end machine-learning workflow, from retail data preparation and temporal feature engineering to model evaluation, API-based inference, testing, and containerization.

It provides a practical foundation for integrating demand forecasting into a broader inventory planning and AI-assisted decision-support system.

---

## License

This project is intended for portfolio and educational demonstration purposes.

The M5 dataset is not included in this repository. Refer to the dataset provider's terms for access and usage conditions.
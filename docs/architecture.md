# Retail Demand Forecasting — System Architecture

## 1. Overview

Retail Demand Forecasting is a machine-learning system that predicts weekly product-store demand using historical sales, calendar, pricing, and demand-pattern features.

The system uses XGBoost for forecasting and exposes predictions through a FastAPI service. The application can be executed locally or packaged into a Docker container.

## 2. High-Level Architecture

```mermaid
flowchart TD
    A["M5 Walmart Dataset"] --> B["Data Validation & Preprocessing"]
    B --> C["Weekly Sales Dataset"]
    C --> D["Feature Engineering"]
    D --> E["Temporal Dataset Generation"]
    E --> F["XGBoost Training & Evaluation"]
    F --> G["Trained XGBoost v3 Model"]
    G --> H["Inference Artifacts"]

    H --> I["Retail Demand Predictor"]
    J["Prediction Request"] --> K["FastAPI"]
    K --> I
    I --> L["Predicted Demand"]
    L --> K
    K --> M["Prediction Response"]

    K --> N["Docker Container"]
```

## 3. Data Pipeline

### Input Data

The system uses the M5 Walmart sales dataset and supporting calendar and pricing information.

The input sources include:

- Historical daily product-store sales.
- Calendar and event information.
- Weekly product-store selling prices.

### Preprocessing

Daily sales are aggregated into calendar-aligned weekly demand.

Data validation checks include:

- Sales total reconciliation.
- Weekly calendar coverage.
- Partial-week detection.
- Price coverage and availability checks.
- Historical feature cutoff validation.

The system excludes incomplete target weeks from model training and evaluation.

## 4. Feature Engineering

The model uses 33 features across five categorical and 28 numerical inputs.

### Demand History

- Lagged demand: 4, 5, 8 and 13 weeks.
- Rolling mean, standard deviation and maximum.
- Recent non-zero demand rate.
- Mean positive demand.
- Weeks since last sale.
- Recent mean demand.
- Historical observation count.

### Calendar Features

- Month, quarter, year and ISO week.
- Event days and event count.
- SNAP days by state.
- Event indicator.

### Pricing Features

- Price available at the four-week cutoff.
- Price available at the eight-week cutoff.
- Lagged prices.
- Price percentage change.

### Categorical Features

- Item ID.
- Department ID.
- Category ID.
- Store ID.
- State ID.

The feature-generation process respects a four-week information delay. Target sales are labels, not model inputs.

## 5. Model Training and Evaluation

The forecasting model is XGBoost version 3.0.

The temporal evaluation setup uses:

- 248 training weeks.
- 4 early-stopping weeks.
- 8 final evaluation weeks.

The champion model achieved:

| Metric | Result |
|---|---:|
| WAPE | 41.085585% |
| MAE | 3.974714 |
| Best iteration | 153 |
| Feature count | 33 |

The model is evaluated against seasonal-naive and last-available-week baselines.

The evaluation is a retrospective rolling-origin temporal holdout, not an untouched never-inspected test set.

## 6. Inference Architecture

The inference layer is implemented in:

`src/retail_forecasting/inference/predictor.py`

Responsibilities:

1. Load the trained XGBoost model.
2. Load the saved categorical vocabularies.
3. Validate incoming feature columns.
4. Reject unknown categorical values.
5. Prepare model-compatible input.
6. Generate predictions.
7. Enforce non-negative predicted demand.

The category vocabulary file preserves the training category levels so inference uses the same categorical encoding.

## 7. API Architecture

The API is implemented using FastAPI.

| Endpoint | Method | Responsibility |
|---|---|---|
| `/health` | GET | Application and model health |
| `/model-info` | GET | Model metadata |
| `/predict` | POST | Generate demand predictions |
| `/docs` | GET | Interactive API documentation |

The prediction endpoint accepts a batch of product-store feature records and returns predicted demand with model version information.

## 8. Containerization

The API is packaged using Docker.

The container includes:

- Python 3.12.
- FastAPI and Uvicorn.
- XGBoost CPU inference.
- The trained model artifact.
- Saved categorical vocabularies.
- Model metadata.

The service runs as a non-root application user.

Docker Compose exposes the service on host port `8001`, mapped to container port `8000`.

A Docker health check monitors the API's `/health` endpoint.

## 9. Repository Structure

```text
retail-demand-forcasting/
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
│   ├── feature_engineering.md
│   └── model_evaluation.md
│
├── scripts/
│
├── src/
│   └── retail_forecasting/
│       ├── api/
│       ├── data/
│       ├── features/
│       └── inference/
│
├── tests/
│   └── unit/
│
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── pyproject.toml
└── README.md
```

## 10. Current Limitations

This implementation is a locally validated, containerized MVP.

It does not currently implement:

- Cloud deployment.
- Authentication or authorization.
- Persistent prediction storage.
- Automated model retraining.
- Production monitoring and alerting.
- A live inventory-management integration.

These are potential future extensions rather than completed capabilities.
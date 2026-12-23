
# Retail Demand Forecasting System

An ML-powered retail demand forecasting system built using Python,
XGBoost, time-series feature engineering, and FastAPI.

The system predicts weekly retail product demand using historical
sales, calendar events, and pricing information.

## 1. Business Problem

Retail businesses need reliable demand forecasts to support inventory
planning, reduce stockouts, and avoid excess inventory.

This project aims to build a forecasting service that learns from
historical retail sales patterns and produces future demand estimates.

## 2. Project Objectives

- Forecast weekly product demand.
- Establish a seasonal-naive baseline.
- Develop an XGBoost forecasting model.
- Engineer leakage-safe time-series features.
- Evaluate predictions using WAPE.
- Perform chronological backtesting.
- Expose forecasts through a FastAPI service.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| Data processing | Pandas, NumPy |
| Machine learning | XGBoost, Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| API | FastAPI, Pydantic |
| Testing | Pytest |
| Code quality | Ruff |
| Version control | Git, GitHub |

## 4. Dataset

M5 Forecasting Accuracy dataset.

Source: https://www.kaggle.com/competitions/m5-forecasting-accuracy/data

Required files:

- sales_train_validation.csv
- calendar.csv
- sell_prices.csv

Dataset files are not committed to this repository.

See [data/README.md](data/README.md) for setup instructions.

## 5. System Architecture

Architecture documentation: [docs/architecture.md](docs/architecture.md)

## 6. Project Structure

See the repository directory structure.

## 7. Installation

Requirements: Python 3.12.

```bash
git clone <YOUR_REPOSITORY_URL>
cd retail-demand-forecasting

python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## 8. Model Evaluation

Evaluation methodology: chronological backtesting and WAPE.

Results will be published after model experiments have been completed.

## 9. API

Forecasting API documentation will be added after implementation.

## 10. Engineering Status

Currently under development.

No model performance or deployment claims are made until verified.

## 11. License

License to be determined.

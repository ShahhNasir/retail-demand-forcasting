
import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from retail_forecasting.api.app import app
from retail_forecasting.inference.predictor import FEATURES

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VALIDATION_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_dataset_v2"
    / "validation"
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def sample_payload():
    files = sorted(VALIDATION_DIR.glob("*.parquet"))

    if not files:
        pytest.skip("Validation data is unavailable.")

    frame = pd.read_parquet(files[0]).head(2)

    # Include only model features and target-week metadata.
    frame = frame[FEATURES + ["target_week"]]

    # Convert pandas NaN values to JSON null values.
    return json.loads(
        frame.to_json(orient="records")
    )


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["model_version"] == "3.0"


def test_model_info_endpoint(client):
    response = client.get("/model-info")

    assert response.status_code == 200

    data = response.json()

    assert data["model_version"] == "3.0"
    assert data["feature_count"] == 33
    assert data["evaluation_metric"] == "WAPE"
    assert data["evaluation_wape_percent"] == pytest.approx(
        41.085585
    )


def test_predict_endpoint(client, sample_payload):
    response = client.post(
        "/predict",
        json=[sample_payload[0]],
    )

    assert response.status_code == 200

    result = response.json()

    assert len(result) == 1
    assert result[0]["item_id"] == sample_payload[0]["item_id"]
    assert result[0]["store_id"] == sample_payload[0]["store_id"]
    assert result[0]["predicted_demand"] >= 0
    assert result[0]["model_version"] == "3.0"


def test_predict_multiple_products(client, sample_payload):
    response = client.post(
        "/predict",
        json=sample_payload,
    )

    assert response.status_code == 200

    results = response.json()

    assert len(results) == len(sample_payload)

    for result in results:
        assert result["predicted_demand"] >= 0
        assert result["model_version"] == "3.0"


def test_predict_rejects_missing_required_feature(
    client,
    sample_payload,
):
    invalid_request = sample_payload[0].copy()
    invalid_request.pop("lag_4")

    response = client.post(
        "/predict",
        json=[invalid_request],
    )

    assert response.status_code == 422


def test_predict_rejects_invalid_month(
    client,
    sample_payload,
):
    invalid_request = sample_payload[0].copy()
    invalid_request["month"] = 15

    response = client.post(
        "/predict",
        json=[invalid_request],
    )

    assert response.status_code == 422


def test_predict_rejects_unexpected_fields(
    client,
    sample_payload,
):
    invalid_request = sample_payload[0].copy()
    invalid_request["unexpected_field"] = "invalid"

    response = client.post(
        "/predict",
        json=[invalid_request],
    )

    assert response.status_code == 422


def test_predict_rejects_unknown_product_category(
    client,
    sample_payload,
):
    invalid_request = sample_payload[0].copy()
    invalid_request["item_id"] = "__UNKNOWN_PRODUCT__"

    response = client.post(
        "/predict",
        json=[invalid_request],
    )

    assert response.status_code == 422
    assert "Unknown categories in 'item_id'" in response.json()["detail"]


def test_predict_rejects_unknown_store_category(
    client,
    sample_payload,
):
    invalid_request = sample_payload[0].copy()
    invalid_request["store_id"] = "__UNKNOWN_STORE__"

    response = client.post(
        "/predict",
        json=[invalid_request],
    )

    assert response.status_code == 422
    assert "Unknown categories in 'store_id'" in response.json()["detail"]

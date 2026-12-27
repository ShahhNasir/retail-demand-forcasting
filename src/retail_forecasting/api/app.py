
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from retail_forecasting.api.schemas import (
    HealthResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
)
from retail_forecasting.inference.predictor import (
    MODEL_VERSION,
    RetailDemandPredictor,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
METADATA_PATH = PROJECT_ROOT / "artifacts" / "model_metadata.json"

predictor = RetailDemandPredictor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the forecasting model when the API starts."""

    logger.info("Loading retail demand forecasting model...")

    try:
        predictor.load_model()
        app.state.model_loaded = True
        logger.info("Model loaded successfully.")
    except Exception:
        app.state.model_loaded = False
        logger.exception("Failed to load forecasting model.")
        raise

    yield

    logger.info("Retail forecasting API shutting down.")


app = FastAPI(
    title="Retail Demand Forecasting API",
    description=(
        "An XGBoost-powered weekly retail demand forecasting service "
        "using historical demand, calendar, pricing, and intermittency features."
    ),
    version=MODEL_VERSION,
    lifespan=lifespan,
)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Monitoring"],
)
def health_check():
    """Return the service and model health."""

    model_loaded = predictor.model is not None

    return HealthResponse(
        status="healthy" if model_loaded else "unavailable",
        model_loaded=model_loaded,
        model_version=MODEL_VERSION,
    )


@app.get(
    "/model-info",
    response_model=ModelInfoResponse,
    tags=["Model"],
)
def model_info():
    """Return the model's evaluation metadata."""

    if not METADATA_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail="Model metadata file is unavailable.",
        )

    try:
        with METADATA_PATH.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        return ModelInfoResponse(
            model_name=metadata["model_name"],
            model_version=metadata["model_version"],
            feature_count=metadata["feature_count"],
            prediction_target=metadata["prediction_target"],
            evaluation_metric=metadata["evaluation_metric"],
            evaluation_wape_percent=metadata["evaluation_wape_percent"],
            evaluation_mae=metadata["evaluation_mae"],
        )

    except (KeyError, ValueError, OSError) as exc:
        logger.exception("Unable to read model metadata.")

        raise HTTPException(
            status_code=503,
            detail="Model metadata is invalid or unavailable.",
        ) from exc


@app.post(
    "/predict",
    response_model=list[PredictionResponse],
    tags=["Forecasting"],
)
def predict_demand(requests: list[PredictionRequest]):
    """Generate weekly demand forecasts for one or more products."""

    if predictor.model is None:
        raise HTTPException(
            status_code=503,
            detail="Forecasting model is not available.",
        )

    if not requests:
        raise HTTPException(
            status_code=422,
            detail="At least one prediction request is required.",
        )

    try:
        records = [
            request.model_dump(
                exclude={"id", "target_week"},
            )
            for request in requests
        ]

        frame = pd.DataFrame(records)

        predictions = predictor.predict(frame)

        results = []

        for request, prediction in zip(
            requests,
            predictions.to_dict(orient="records"),
        ):
            results.append(
                PredictionResponse(
                    item_id=request.item_id,
                    store_id=request.store_id,
                    target_week=request.target_week,
                    predicted_demand=float(
                        prediction["predicted_demand"]
                    ),
                    model_version=prediction["model_version"],
                )
            )

        return results

    except (ValueError, TypeError) as exc:
        logger.warning("Invalid prediction input: %s", exc)

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Unexpected forecasting error.")

        raise HTTPException(
            status_code=500,
            detail="An unexpected forecasting error occurred.",
        ) from exc


@app.exception_handler(Exception)
async def unexpected_exception_handler(request, exc):
    """Return a generic response for unexpected server errors."""

    logger.exception("Unhandled API exception.")

    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error."
        },
    )

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parents[3]

ARTIFACTS_DIR = Path(
    os.getenv(
        "RETAIL_FORECAST_ARTIFACT_DIR",
        str(PROJECT_ROOT / "artifacts"),
    )
)

DEFAULT_MODEL_PATH = (
    ARTIFACTS_DIR / "retail_demand_xgboost_v3.json"
)

DEFAULT_CATEGORY_PATH = (
    ARTIFACTS_DIR / "category_vocabularies.json"
)

MODEL_VERSION = "3.0"

CATEGORICAL_FEATURES = [
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
]

NUMERIC_FEATURES = [
    "lag_4",
    "lag_5",
    "lag_8",
    "lag_13",
    "rolling_mean_4",
    "rolling_std_4",
    "rolling_max_4",
    "rolling_mean_8",
    "event_days",
    "event_count",
    "snap_days_CA",
    "snap_days_TX",
    "snap_days_WI",
    "month",
    "quarter",
    "year",
    "iso_week",
    "has_event",
    "price_lag_4w",
    "price_lag_8w",
    "price_available_at_cutoff",
    "price_available_8w",
    "price_change_pct",
    "recent_nonzero_rate",
    "recent_mean_positive_demand",
    "weeks_since_last_sale",
    "recent_mean_demand",
    "demand_history_weeks",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


class RetailDemandPredictor:
    """Load and run the trained retail demand forecasting model."""

    def __init__(
        self,
        model_path=None,
        category_path=None,
    ):
        self.model_path = Path(
            model_path or DEFAULT_MODEL_PATH
        )

        self.category_path = Path(
            category_path or DEFAULT_CATEGORY_PATH
        )

        self.model = None
        self.category_levels = None

    def load_category_vocabularies(self):
        """Load the exact categorical vocabularies used during training."""

        if not self.category_path.is_file():
            raise FileNotFoundError(
                f"Category vocabulary file not found: "
                f"{self.category_path}"
            )

        with self.category_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        if data.get("model_version") != MODEL_VERSION:
            raise ValueError(
                "Category vocabulary model version mismatch."
            )

        vocabularies = data.get("categorical_features")

        if not isinstance(vocabularies, dict):
            raise ValueError(
                "Invalid categorical vocabulary structure."
            )

        if set(vocabularies) != set(CATEGORICAL_FEATURES):
            raise ValueError(
                "Category vocabulary feature schema mismatch."
            )

        validated_vocabularies = {}

        for column in CATEGORICAL_FEATURES:
            levels = vocabularies[column]

            if not isinstance(levels, list) or not levels:
                raise ValueError(
                    f"Invalid category levels for '{column}'."
                )

            if not all(isinstance(value, str) for value in levels):
                raise ValueError(
                    f"Category levels for '{column}' must be strings."
                )

            if len(levels) != len(set(levels)):
                raise ValueError(
                    f"Duplicate category values found in '{column}'."
                )

            validated_vocabularies[column] = levels

        self.category_levels = validated_vocabularies

        return self

    def load_model(self):
        """Load model and verify its feature schema."""

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model file not found: {self.model_path}"
            )

        self.load_category_vocabularies()

        model = xgb.XGBRegressor()
        model.load_model(self.model_path)

        saved_features = model.get_booster().feature_names

        if saved_features != FEATURES:
            raise ValueError(
                "Model feature schema does not match "
                "the inference feature schema."
            )

        self.model = model

        return self

    @staticmethod
    def validate_input(frame, category_levels=None):
        """Validate and prepare model input features."""

        if not isinstance(frame, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if frame.empty:
            raise ValueError(
                "Input DataFrame cannot be empty."
            )

        missing_columns = [
            column
            for column in FEATURES
            if column not in frame.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required features: {missing_columns}"
            )

        X = frame[FEATURES].copy()

        for column in CATEGORICAL_FEATURES:
            if X[column].isna().any():
                raise ValueError(
                    f"Categorical feature '{column}' "
                    "contains missing values."
                )

            values = X[column].astype(str)

            if category_levels is not None:
                known_categories = set(category_levels[column])

                unknown_categories = (
                    set(values.unique()) - known_categories
                )

                if unknown_categories:
                    unknown = sorted(unknown_categories)

                    raise ValueError(
                        f"Unknown categories in '{column}': {unknown}"
                    )

                X[column] = pd.Categorical(
                    values,
                    categories=category_levels[column],
                )
            else:
                X[column] = values.astype("category")

        for column in NUMERIC_FEATURES:
            try:
                X[column] = pd.to_numeric(
                    X[column],
                    errors="raise",
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Feature '{column}' must contain numeric values."
                ) from exc

            values = X[column].to_numpy(dtype=np.float64)

            if np.isinf(values).any():
                raise ValueError(
                    f"Feature '{column}' contains infinite values."
                )

        return X

    def predict(self, frame):
        """Generate non-negative demand predictions."""

        if self.model is None:
            raise RuntimeError(
                "Model is not loaded. Call load_model() first."
            )

        if self.category_levels is None:
            raise RuntimeError(
                "Category vocabularies are not loaded."
            )

        X = self.validate_input(
            frame,
            category_levels=self.category_levels,
        )

        predictions = self.model.predict(X)

        if not np.isfinite(predictions).all():
            raise ValueError(
                "Model generated non-finite predictions."
            )

        predictions = np.maximum(
            predictions,
            0.0,
        )

        return pd.DataFrame(
            {
                "predicted_demand": predictions,
                "model_version": MODEL_VERSION,
            },
            index=frame.index,
        )

    def predict_with_metadata(self, frame):
        """Return predictions together with available product metadata."""

        predictions = self.predict(frame)

        metadata_columns = [
            column
            for column in [
                "id",
                "item_id",
                "dept_id",
                "cat_id",
                "store_id",
                "state_id",
                "target_week",
            ]
            if column in frame.columns
        ]

        metadata = frame[metadata_columns].copy()

        return pd.concat(
            [
                metadata.reset_index(drop=True),
                predictions.reset_index(drop=True),
            ],
            axis=1,
        )

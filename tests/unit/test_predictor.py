
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from retail_forecasting.inference.predictor import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    RetailDemandPredictor,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "artifacts" / "retail_demand_xgboost_v3.json"
VALIDATION_DIR = (
    PROJECT_ROOT / "data" / "processed" / "model_dataset_v2" / "validation"
)


@pytest.fixture(scope="module")
def predictor():
    return RetailDemandPredictor(MODEL_PATH).load_model()


@pytest.fixture(scope="module")
def sample_frame():
    files = sorted(VALIDATION_DIR.glob("*.parquet"))

    if not files:
        pytest.skip("Validation Parquet files are unavailable.")

    frame = pd.read_parquet(files[0]).head(10).copy()

    return frame


def test_model_loads(predictor):
    assert predictor.model is not None
    assert predictor.model_path.is_file()


def test_model_feature_schema_matches(predictor):
    saved_features = predictor.model.get_booster().feature_names

    assert saved_features == FEATURES
    assert len(FEATURES) == 33


def test_prediction_returns_expected_columns(predictor, sample_frame):
    result = predictor.predict(sample_frame)

    assert list(result.columns) == [
        "predicted_demand",
        "model_version",
    ]


def test_predictions_are_non_negative(predictor, sample_frame):
    result = predictor.predict(sample_frame)

    assert (result["predicted_demand"] >= 0).all()


def test_predictions_are_finite(predictor, sample_frame):
    result = predictor.predict(sample_frame)

    assert np.isfinite(result["predicted_demand"]).all()


def test_prediction_preserves_input_index(predictor, sample_frame):
    result = predictor.predict(sample_frame)

    assert result.index.equals(sample_frame.index)


def test_metadata_is_preserved(predictor, sample_frame):
    result = predictor.predict_with_metadata(sample_frame)

    for column in [
        "id",
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
        "target_week",
    ]:
        if column in sample_frame.columns:
            assert column in result.columns
            assert result[column].equals(
                sample_frame[column].reset_index(drop=True)
            )


def test_batch_and_individual_predictions_match(
    predictor,
    sample_frame,
):
    batch_predictions = predictor.predict(sample_frame)[
        "predicted_demand"
    ].to_numpy()

    individual_predictions = np.array(
        [
            predictor.predict(sample_frame.iloc[[i]])[
                "predicted_demand"
            ].iloc[0]
            for i in range(len(sample_frame))
        ]
    )

    np.testing.assert_allclose(
        batch_predictions,
        individual_predictions,
        rtol=1e-5,
        atol=1e-5,
    )


def test_empty_input_is_rejected():
    with pytest.raises(ValueError, match="cannot be empty"):
        RetailDemandPredictor.validate_input(pd.DataFrame())


def test_non_dataframe_input_is_rejected():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        RetailDemandPredictor.validate_input([])


def test_missing_features_are_rejected(sample_frame):
    incomplete = sample_frame.drop(columns=[FEATURES[0]])

    with pytest.raises(ValueError, match="Missing required features"):
        RetailDemandPredictor.validate_input(incomplete)


def test_missing_categorical_values_are_rejected(sample_frame):
    invalid = sample_frame.copy()
    invalid.loc[invalid.index[0], CATEGORICAL_FEATURES[0]] = None

    with pytest.raises(ValueError, match="contains missing values"):
        RetailDemandPredictor.validate_input(invalid)


def test_infinite_numeric_values_are_rejected(sample_frame):
    invalid = sample_frame.copy()
    invalid.loc[invalid.index[0], NUMERIC_FEATURES[0]] = np.inf

    with pytest.raises(ValueError, match="contains infinite values"):
        RetailDemandPredictor.validate_input(invalid)


def test_prediction_requires_loaded_model(sample_frame):
    predictor = RetailDemandPredictor(MODEL_PATH)

    with pytest.raises(RuntimeError, match="Model is not loaded"):
        predictor.predict(sample_frame)


def test_missing_model_file_is_rejected(tmp_path):
    missing_model = tmp_path / "missing_model.json"
    predictor = RetailDemandPredictor(missing_model)

    with pytest.raises(FileNotFoundError, match="Model file not found"):
        predictor.load_model()


@pytest.mark.parametrize(
    "column",
    CATEGORICAL_FEATURES,
)
def test_unknown_categories_are_rejected(
    predictor,
    sample_frame,
    column,
):
    invalid = sample_frame.copy()
    invalid.loc[invalid.index[0], column] = "__UNKNOWN_CATEGORY__"

    with pytest.raises(
        ValueError,
        match=f"Unknown categories in '{column}'",
    ):
        predictor.validate_input(
            invalid,
            category_levels=predictor.category_levels,
        )


def test_inference_uses_exact_training_category_levels(
    predictor,
    sample_frame,
):
    prepared = predictor.validate_input(
        sample_frame,
        category_levels=predictor.category_levels,
    )

    for column in CATEGORICAL_FEATURES:
        assert (
            prepared[column].cat.categories.tolist()
            == predictor.category_levels[column]
        )


def test_missing_category_vocabulary_file_is_rejected(tmp_path):
    missing_file = tmp_path / "missing_categories.json"

    predictor = RetailDemandPredictor(
        category_path=missing_file,
    )

    with pytest.raises(
        FileNotFoundError,
        match="Category vocabulary file not found",
    ):
        predictor.load_model()


def test_category_vocabulary_version_mismatch_is_rejected(
    tmp_path,
):
    vocabulary_file = tmp_path / "wrong_version.json"

    vocabulary_file.write_text(
        json.dumps({"model_version": "2.0"}),
        encoding="utf-8",
    )

    predictor = RetailDemandPredictor(
        category_path=vocabulary_file,
    )

    with pytest.raises(
        ValueError,
        match="model version mismatch",
    ):
        predictor.load_model()

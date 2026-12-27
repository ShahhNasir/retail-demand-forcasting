
from pathlib import Path
import gc

import numpy as np
import pandas as pd
import xgboost as xgb


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "model_dataset_v2"
MANIFEST_PATH = DATA_DIR / "manifest.csv"
WEEKLY_PATH = ROOT / "data" / "processed" / "weekly_sales.parquet"

ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "retail_demand_xgboost_v3.json"
PREDICTIONS_PATH = ARTIFACTS / "test_predictions_v3.csv"
METRICS_PATH = ARTIFACTS / "test_metrics_v3.csv"

TARGET = "target_sales"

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


def load_positions(manifest, positions, description):
    selected = manifest[
        manifest["target_position"].isin(positions)
    ].sort_values("target_position")

    if len(selected) != len(positions):
        raise ValueError(
            f"{description}: expected {len(positions)} files, "
            f"found {len(selected)}"
        )

    frames = []

    for index, row in enumerate(selected.itertuples(index=False), 1):
        frame = pd.read_parquet(ROOT / row.file)
        frames.append(frame)

        if index % 25 == 0 or index == len(selected):
            print(
                f"{description}: loaded {index}/{len(selected)} weeks"
            )

    return pd.concat(frames, ignore_index=True)


def prepare_features(frame, category_levels):
    X = frame[FEATURES].copy()

    for column in CATEGORICAL_FEATURES:
        X[column] = pd.Categorical(
            X[column],
            categories=category_levels[column],
        )

    X[NUMERIC_FEATURES] = X[NUMERIC_FEATURES].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return X


def calculate_wape(actual, predicted):
    denominator = np.abs(actual).sum()

    if denominator == 0:
        raise ValueError("WAPE denominator is zero.")

    return np.abs(actual - predicted).sum() / denominator * 100


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST_PATH)
    weekly_sales = pd.read_parquet(WEEKLY_PATH)

    weekly_columns = [
        column for column in weekly_sales.columns
        if column.startswith("week_")
    ]

    weekly_index = weekly_sales.set_index("id")

    fit_positions = list(range(13, 261))
    early_stop_positions = list(range(261, 265))
    test_positions = list(range(265, 273))

    print("\nPARTITION SIZES")
    print("Model training weeks:", len(fit_positions))
    print("Early stopping weeks:", len(early_stop_positions))
    print("Final evaluation weeks:", len(test_positions))

    # 1. Load model-training partition
    print("\nLoading model-training data...")
    fit_frame = load_positions(
        manifest, fit_positions, "Training"
    )

    category_levels = {
        column: fit_frame[column].dropna().unique().tolist()
        for column in CATEGORICAL_FEATURES
    }

    X_train = prepare_features(fit_frame, category_levels)
    y_train = fit_frame[TARGET].to_numpy(dtype=np.float32)

    print("Training matrix:", X_train.shape)

    del fit_frame
    gc.collect()

    # 2. Load early-stopping partition
    print("\nLoading early-stopping data...")
    early_frame = load_positions(
        manifest, early_stop_positions, "Early stopping"
    )

    X_early = prepare_features(early_frame, category_levels)
    y_early = early_frame[TARGET].to_numpy(dtype=np.float32)

    print("Early-stopping matrix:", X_early.shape)

    del early_frame
    gc.collect()

    # 3. Train model without using final evaluation data
    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=1200,
        learning_rate=0.05,
        max_depth=8,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=5.0,
        tree_method="hist",
        enable_categorical=True,
        max_bin=256,
        n_jobs=6,
        random_state=42,
        early_stopping_rounds=50,
        eval_metric="mae",
    )

    print("\nTraining XGBoost...")
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_early, y_early)],
        verbose=50,
    )

    print("\nBest iteration:", model.best_iteration)

    del X_train, y_train, X_early, y_early
    gc.collect()

    # 4. Evaluate on final eight weeks
    print("\nEvaluating final holdout...")

    prediction_frames = []

    for position in test_positions:
        row = manifest.loc[
            manifest["target_position"] == position
        ].iloc[0]

        frame = pd.read_parquet(ROOT / row["file"])
        X_test = prepare_features(frame, category_levels)

        actual = frame[TARGET].to_numpy(dtype=np.float64)

        prediction = model.predict(X_test)
        prediction = np.maximum(prediction, 0)

        last_week = frame["lag_4"].to_numpy(dtype=np.float64)

        seasonal_week = weekly_columns[position - 52]
        seasonal = weekly_index.loc[
            frame["id"].to_numpy(),
            seasonal_week,
        ].to_numpy(dtype=np.float64)

        prediction_frames.append(
            pd.DataFrame(
                {
                    "id": frame["id"].to_numpy(),
                    "target_week": row["target_week"],
                    "actual": actual,
                    "xgboost_prediction": prediction,
                    "last_week_prediction": last_week,
                    "seasonal_naive_prediction": seasonal,
                }
            )
        )

        print("Evaluated:", row["target_week"])

        del frame, X_test
        gc.collect()

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    actual = predictions["actual"].to_numpy()
    xgb_prediction = predictions[
        "xgboost_prediction"
    ].to_numpy()

    last_prediction = predictions[
        "last_week_prediction"
    ].to_numpy()

    seasonal_prediction = predictions[
        "seasonal_naive_prediction"
    ].to_numpy()

    metrics = pd.DataFrame(
        [
            {
                "model": "XGBoost",
                "aggregate_wape": calculate_wape(
                    actual, xgb_prediction
                ),
                "mae": np.mean(np.abs(actual - xgb_prediction)),
            },
            {
                "model": "Last available week (t-4)",
                "aggregate_wape": calculate_wape(
                    actual, last_prediction
                ),
                "mae": np.mean(np.abs(actual - last_prediction)),
            },
            {
                "model": "Seasonal naive (t-52)",
                "aggregate_wape": calculate_wape(
                    actual, seasonal_prediction
                ),
                "mae": np.mean(np.abs(actual - seasonal_prediction)),
            },
        ]
    )

    predictions.to_csv(PREDICTIONS_PATH, index=False)
    metrics.to_csv(METRICS_PATH, index=False)
    model.save_model(MODEL_PATH)

    print("\nFINAL HOLDOUT RESULTS")
    print("-" * 65)
    print(metrics.to_string(index=False))

    print("\nBest iteration:", model.best_iteration)
    print("Model saved:", MODEL_PATH)
    print("Predictions saved:", PREDICTIONS_PATH)
    print("Metrics saved:", METRICS_PATH)


if __name__ == "__main__":
    main()

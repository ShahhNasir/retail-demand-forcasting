
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

WEEKLY_PATH = ROOT / "data" / "processed" / "weekly_sales.parquet"
MANIFEST_PATH = (
    ROOT
    / "data"
    / "processed"
    / "model_dataset"
    / "manifest.csv"
)
OUTPUT_PATH = ROOT / "artifacts" / "baseline_results.csv"


def calculate_wape(actual, predicted):
    denominator = np.sum(np.abs(actual))

    if denominator == 0:
        raise ValueError("WAPE is undefined because actual demand sums to zero.")

    return np.sum(np.abs(actual - predicted)) / denominator * 100


def main():
    weekly_sales = pd.read_parquet(WEEKLY_PATH)
    manifest = pd.read_csv(MANIFEST_PATH)

    weekly_columns = [
        column
        for column in weekly_sales.columns
        if column.startswith("week_")
    ]

    weekly_index = weekly_sales.set_index("id")

    validation_manifest = manifest[
        manifest["split"] == "validation"
    ].copy()

    if len(validation_manifest) != 8:
        raise ValueError(
            f"Expected 8 validation weeks, got {len(validation_manifest)}"
        )

    results = []

    for row in validation_manifest.itertuples(index=False):
        frame = pd.read_parquet(ROOT / row.file)

        position = int(row.target_position)
        target_week = row.target_week

        seasonal_week = weekly_columns[position - 52]

        actual = frame["target_sales"].to_numpy(dtype=np.float64)

        last_week_prediction = (
            frame["lag_4"].to_numpy(dtype=np.float64)
        )

        seasonal_prediction = (
            weekly_index.loc[
                frame["id"].to_numpy(),
                seasonal_week,
            ].to_numpy(dtype=np.float64)
        )

        results.append(
            {
                "target_week": target_week,
                "last_week_wape": calculate_wape(
                    actual,
                    last_week_prediction,
                ),
                "seasonal_naive_wape": calculate_wape(
                    actual,
                    seasonal_prediction,
                ),
                "actual_total": actual.sum(),
            }
        )

    results_df = pd.DataFrame(results)

    total_actual = results_df["actual_total"].sum()

    # Aggregate WAPE must be calculated from summed errors,
    # not by simply averaging weekly WAPE percentages.
    aggregate_errors = {"last_week": 0.0, "seasonal_naive": 0.0}

    for row in validation_manifest.itertuples(index=False):
        frame = pd.read_parquet(ROOT / row.file)
        position = int(row.target_position)

        actual = frame["target_sales"].to_numpy(dtype=np.float64)
        last_prediction = frame["lag_4"].to_numpy(dtype=np.float64)

        seasonal_week = weekly_columns[position - 52]
        seasonal_prediction = weekly_index.loc[
            frame["id"].to_numpy(),
            seasonal_week,
        ].to_numpy(dtype=np.float64)

        aggregate_errors["last_week"] += np.abs(
            actual - last_prediction
        ).sum()

        aggregate_errors["seasonal_naive"] += np.abs(
            actual - seasonal_prediction
        ).sum()

    aggregate = pd.DataFrame(
        [
            {
                "model": "Last available week (lag_4)",
                "aggregate_wape": (
                    aggregate_errors["last_week"] / total_actual * 100
                ),
            },
            {
                "model": "Seasonal naive (t-52)",
                "aggregate_wape": (
                    aggregate_errors["seasonal_naive"] / total_actual * 100
                ),
            },
        ]
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nWEEKLY BASELINE RESULTS")
    print("-" * 65)
    print(results_df.to_string(index=False))

    print("\nAGGREGATE BASELINE RESULTS")
    print("-" * 65)
    print(aggregate.to_string(index=False))

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

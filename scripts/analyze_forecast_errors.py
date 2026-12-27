
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_PATH = ROOT / "artifacts" / "test_predictions.csv"
WEEKLY_PATH = ROOT / "data" / "processed" / "weekly_sales.parquet"
OUTPUT_DIR = ROOT / "artifacts" / "error_analysis"


def calculate_metrics(group):
    actual = group["actual"].to_numpy(dtype=float)
    predicted = group["xgboost_prediction"].to_numpy(dtype=float)

    actual_total = np.abs(actual).sum()

    if actual_total == 0:
        wape = np.nan
    else:
        wape = np.abs(actual - predicted).sum() / actual_total * 100

    bias = (
        (predicted - actual).sum() / actual_total * 100
        if actual_total > 0
        else np.nan
    )

    return pd.Series(
        {
            "records": len(group),
            "actual_demand": actual.sum(),
            "wape": wape,
            "mae": np.abs(actual - predicted).mean(),
            "bias_pct": bias,
        }
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_csv(PREDICTIONS_PATH)
    weekly_sales = pd.read_parquet(WEEKLY_PATH)

    metadata = weekly_sales[
        ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    ]

    predictions = predictions.merge(
        metadata,
        on="id",
        how="left",
        validate="many_to_one",
    )

    if predictions["cat_id"].isna().any():
        raise ValueError("Some prediction rows have no category metadata.")

    predictions["absolute_error"] = np.abs(
        predictions["actual"] - predictions["xgboost_prediction"]
    )

    predictions["signed_error"] = (
        predictions["xgboost_prediction"] - predictions["actual"]
    )

    # 1. Overall performance by week
    weekly = (
        predictions.groupby("target_week")
        .apply(calculate_metrics, include_groups=False)
        .reset_index()
    )

    # 2. Performance by product category
    category = (
        predictions.groupby("cat_id")
        .apply(calculate_metrics, include_groups=False)
        .reset_index()
        .sort_values("wape", ascending=False)
    )

    # 3. Performance by store
    store = (
        predictions.groupby("store_id")
        .apply(calculate_metrics, include_groups=False)
        .reset_index()
        .sort_values("wape", ascending=False)
    )

    # 4. Performance by department
    department = (
        predictions.groupby("dept_id")
        .apply(calculate_metrics, include_groups=False)
        .reset_index()
        .sort_values("wape", ascending=False)
    )

    # Save reports
    weekly.to_csv(OUTPUT_DIR / "weekly_performance.csv", index=False)
    category.to_csv(OUTPUT_DIR / "category_performance.csv", index=False)
    store.to_csv(OUTPUT_DIR / "store_performance.csv", index=False)
    department.to_csv(
        OUTPUT_DIR / "department_performance.csv",
        index=False,
    )

    print("\nWEEKLY PERFORMANCE")
    print("-" * 65)
    print(weekly.to_string(index=False))

    print("\nCATEGORY PERFORMANCE — WORST 10")
    print("-" * 65)
    print(category.head(10).to_string(index=False))

    print("\nSTORE PERFORMANCE")
    print("-" * 65)
    print(store.to_string(index=False))

    print("\nDEPARTMENT PERFORMANCE — WORST 10")
    print("-" * 65)
    print(department.head(10).to_string(index=False))

    print("\nREPORTS SAVED TO:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

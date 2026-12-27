
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
OUTPUT = ARTIFACTS / "error_analysis"

PREDICTIONS = ARTIFACTS / "test_predictions.csv"
WEEKLY_SALES = ROOT / "data" / "processed" / "weekly_sales.parquet"


def calculate_metrics(group):
    actual = group["actual"].to_numpy(dtype=float)
    xgb_pred = group["xgboost_prediction"].to_numpy(dtype=float)
    baseline = group["last_week_prediction"].to_numpy(dtype=float)

    total = np.abs(actual).sum()

    return pd.Series(
        {
            "records": len(group),
            "actual_demand": actual.sum(),
            "zero_actual_pct": (actual == 0).mean() * 100,
            "xgb_wape": (
                np.abs(actual - xgb_pred).sum() / total * 100
                if total > 0 else np.nan
            ),
            "lag4_wape": (
                np.abs(actual - baseline).sum() / total * 100
                if total > 0 else np.nan
            ),
            "xgb_mae": np.abs(actual - xgb_pred).mean(),
            "lag4_mae": np.abs(actual - baseline).mean(),
            "xgb_bias_pct": (
                (xgb_pred - actual).sum() / total * 100
                if total > 0 else np.nan
            ),
            "xgb_error_on_zero_actual": (
                xgb_pred[actual == 0].sum()
            ),
            "lag4_error_on_zero_actual": (
                baseline[actual == 0].sum()
            ),
        }
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_csv(PREDICTIONS)
    sales = pd.read_parquet(WEEKLY_SALES)

    metadata = sales[
        ["id", "dept_id", "cat_id", "store_id"]
    ]

    data = predictions.merge(
        metadata,
        on="id",
        how="left",
        validate="many_to_one",
    )

    if data["dept_id"].isna().any():
        raise ValueError("Missing department metadata.")

    # Department comparison
    department = (
        data.groupby("dept_id")
        .apply(calculate_metrics, include_groups=False)
        .reset_index()
        .sort_values("xgb_wape", ascending=False)
    )

    # Category comparison
    category = (
        data.groupby("cat_id")
        .apply(calculate_metrics, include_groups=False)
        .reset_index()
        .sort_values("xgb_wape", ascending=False)
    )

    # Store comparison
    store = (
        data.groupby("store_id")
        .apply(calculate_metrics, include_groups=False)
        .reset_index()
        .sort_values("xgb_wape", ascending=False)
    )

    # Zero vs positive actual demand
    data["demand_type"] = np.where(
        data["actual"] == 0,
        "Zero actual demand",
        "Positive actual demand",
    )

    demand_type = (
        data.groupby("demand_type")
        .apply(calculate_metrics, include_groups=False)
        .reset_index()
    )

    department.to_csv(OUTPUT / "model_comparison_department.csv", index=False)
    category.to_csv(OUTPUT / "model_comparison_category.csv", index=False)
    store.to_csv(OUTPUT / "model_comparison_store.csv", index=False)
    demand_type.to_csv(OUTPUT / "model_comparison_demand_type.csv", index=False)

    print("\nMODEL COMPARISON BY DEPARTMENT")
    print("-" * 110)
    print(department.to_string(index=False))

    print("\nMODEL COMPARISON BY CATEGORY")
    print("-" * 110)
    print(category.to_string(index=False))

    print("\nMODEL COMPARISON BY STORE")
    print("-" * 110)
    print(store.to_string(index=False))

    print("\nMODEL COMPARISON BY ACTUAL DEMAND TYPE")
    print("-" * 110)
    print(demand_type.to_string(index=False))

    print("\nReports saved to:", OUTPUT)


if __name__ == "__main__":
    main()

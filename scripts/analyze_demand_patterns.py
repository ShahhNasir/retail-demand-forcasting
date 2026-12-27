
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS = ROOT / "artifacts" / "test_predictions.csv"
WEEKLY_SALES = ROOT / "data" / "processed" / "weekly_sales.parquet"
OUTPUT = ROOT / "artifacts" / "error_analysis"


def summarize(group):
    actual = group["actual"].to_numpy(dtype=float)
    predicted = group["xgboost_prediction"].to_numpy(dtype=float)

    actual_total = actual.sum()

    return pd.Series(
        {
            "records": len(group),
            "actual_demand": actual_total,
            "zero_demand_pct": (actual == 0).mean() * 100,
            "positive_demand_weeks_pct": (actual > 0).mean() * 100,
            "wape": (
                np.abs(actual - predicted).sum() / actual_total * 100
                if actual_total > 0 else np.nan
            ),
            "bias_pct": (
                (predicted - actual).sum() / actual_total * 100
                if actual_total > 0 else np.nan
            ),
        }
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_csv(PREDICTIONS)
    sales = pd.read_parquet(WEEKLY_SALES)

    metadata = sales[
        ["id", "item_id", "dept_id", "cat_id", "store_id"]
    ]

    data = predictions.merge(
        metadata,
        on="id",
        how="left",
        validate="many_to_one",
    )

    if data["dept_id"].isna().any():
        raise ValueError("Missing department metadata.")

    # 1. Department-level demand sparsity
    department = (
        data.groupby("dept_id")
        .apply(summarize, include_groups=False)
        .reset_index()
        .sort_values("wape", ascending=False)
    )

    # 2. Category-level demand sparsity
    category = (
        data.groupby("cat_id")
        .apply(summarize, include_groups=False)
        .reset_index()
        .sort_values("wape", ascending=False)
    )

    # 3. Product-level results across all eight weeks
    product = (
        data.groupby(
            ["id", "item_id", "dept_id", "cat_id", "store_id"]
        )
        .apply(summarize, include_groups=False)
        .reset_index()
    )

    # Exclude products with extremely little actual demand
    eligible = product[product["actual_demand"] >= 10].copy()

    worst_products = eligible.sort_values(
        "wape", ascending=False
    ).head(20)

    # 4. Prediction behavior for zero-demand observations
    zero_actual = data[data["actual"] == 0]

    zero_prediction_summary = pd.DataFrame(
        [
            {
                "zero_actual_records": len(zero_actual),
                "mean_prediction_when_actual_zero": (
                    zero_actual["xgboost_prediction"].mean()
                ),
                "median_prediction_when_actual_zero": (
                    zero_actual["xgboost_prediction"].median()
                ),
                "total_predicted_demand_when_actual_zero": (
                    zero_actual["xgboost_prediction"].sum()
                ),
            }
        ]
    )

    department.to_csv(
        OUTPUT / "demand_sparsity_by_department.csv",
        index=False,
    )
    category.to_csv(
        OUTPUT / "demand_sparsity_by_category.csv",
        index=False,
    )
    worst_products.to_csv(
        OUTPUT / "worst_product_series.csv",
        index=False,
    )
    zero_prediction_summary.to_csv(
        OUTPUT / "zero_demand_predictions.csv",
        index=False,
    )

    print("\nDEMAND SPARSITY BY DEPARTMENT")
    print("-" * 75)
    print(department.to_string(index=False))

    print("\nDEMAND SPARSITY BY CATEGORY")
    print("-" * 75)
    print(category.to_string(index=False))

    print("\nWORST 20 PRODUCT SERIES (MINIMUM ACTUAL DEMAND = 10)")
    print("-" * 75)
    print(worst_products.to_string(index=False))

    print("\nPREDICTIONS WHEN ACTUAL DEMAND IS ZERO")
    print("-" * 75)
    print(zero_prediction_summary.to_string(index=False))

    print("\nReports saved to:", OUTPUT)


if __name__ == "__main__":
    main()

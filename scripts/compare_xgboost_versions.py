
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
OUTPUT = ARTIFACTS / "error_analysis"

V2_PATH = ARTIFACTS / "test_predictions.csv"
V3_PATH = ARTIFACTS / "test_predictions_v3.csv"
WEEKLY_PATH = ROOT / "data" / "processed" / "weekly_sales.parquet"


def summarize(group):
    actual = group["actual"].to_numpy(dtype=float)
    v2 = group["xgboost_v2"].to_numpy(dtype=float)
    v3 = group["xgboost_v3"].to_numpy(dtype=float)

    total = np.abs(actual).sum()
    zero_mask = actual == 0

    return pd.Series(
        {
            "records": len(group),
            "actual_demand": actual.sum(),
            "v2_wape": (
                np.abs(actual - v2).sum() / total * 100
                if total > 0 else np.nan
            ),
            "v3_wape": (
                np.abs(actual - v3).sum() / total * 100
                if total > 0 else np.nan
            ),
            "wape_improvement_pp": (
                (
                    np.abs(actual - v2).sum()
                    - np.abs(actual - v3).sum()
                ) / total * 100
                if total > 0 else np.nan
            ),
            "v2_mae": np.abs(actual - v2).mean(),
            "v3_mae": np.abs(actual - v3).mean(),
            "v2_bias_pct": (
                (v2 - actual).sum() / total * 100
                if total > 0 else np.nan
            ),
            "v3_bias_pct": (
                (v3 - actual).sum() / total * 100
                if total > 0 else np.nan
            ),
            "v2_prediction_on_zero": v2[zero_mask].sum(),
            "v3_prediction_on_zero": v3[zero_mask].sum(),
        }
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    v2 = pd.read_csv(V2_PATH)
    v3 = pd.read_csv(V3_PATH)

    keys = ["id", "target_week"]

    v2 = v2[keys + ["actual", "xgboost_prediction"]].rename(
        columns={"xgboost_prediction": "xgboost_v2"}
    )

    v3 = v3[keys + ["actual", "xgboost_prediction"]].rename(
        columns={
            "actual": "actual_v3",
            "xgboost_prediction": "xgboost_v3",
        }
    )

    data = v2.merge(
        v3,
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    if not (data["_merge"] == "both").all():
        raise ValueError("V2 and V3 prediction records do not match.")

    if not np.allclose(data["actual"], data["actual_v3"]):
        raise ValueError("Actual targets differ between versions.")

    data = data.drop(columns=["actual_v3", "_merge"])

    sales = pd.read_parquet(WEEKLY_PATH)

    metadata = sales[
        ["id", "dept_id", "cat_id", "store_id"]
    ]

    data = data.merge(
        metadata,
        on="id",
        how="left",
        validate="many_to_one",
    )

    if data["dept_id"].isna().any():
        raise ValueError("Missing department metadata.")

    # Overall comparison
    overall = summarize(data).to_frame().T

    # Segment comparisons
    department = (
        data.groupby("dept_id")
        .apply(summarize, include_groups=False)
        .reset_index()
        .sort_values("wape_improvement_pp")
    )

    category = (
        data.groupby("cat_id")
        .apply(summarize, include_groups=False)
        .reset_index()
        .sort_values("wape_improvement_pp")
    )

    store = (
        data.groupby("store_id")
        .apply(summarize, include_groups=False)
        .reset_index()
        .sort_values("wape_improvement_pp")
    )

    data["demand_type"] = np.where(
        data["actual"] == 0,
        "Zero actual demand",
        "Positive actual demand",
    )

    demand_type = (
        data.groupby("demand_type")
        .apply(summarize, include_groups=False)
        .reset_index()
    )

    overall.to_csv(OUTPUT / "v2_v3_overall.csv", index=False)
    department.to_csv(OUTPUT / "v2_v3_department.csv", index=False)
    category.to_csv(OUTPUT / "v2_v3_category.csv", index=False)
    store.to_csv(OUTPUT / "v2_v3_store.csv", index=False)
    demand_type.to_csv(OUTPUT / "v2_v3_demand_type.csv", index=False)

    print("\nOVERALL V2 VS V3")
    print("-" * 100)
    print(overall.to_string(index=False))

    print("\nDEPARTMENT COMPARISON")
    print("-" * 100)
    print(department.to_string(index=False))

    print("\nCATEGORY COMPARISON")
    print("-" * 100)
    print(category.to_string(index=False))

    print("\nSTORE COMPARISON")
    print("-" * 100)
    print(store.to_string(index=False))

    print("\nZERO VS POSITIVE DEMAND")
    print("-" * 100)
    print(demand_type.to_string(index=False))

    print("\nReports saved to:", OUTPUT)


if __name__ == "__main__":
    main()

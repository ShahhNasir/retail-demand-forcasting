
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FEATURES_PATH = (
    ROOT / "data" / "processed" / "integrated_feature_sample.parquet"
)
PRICES_PATH = ROOT / "data" / "raw" / "sell_prices.csv"


def main() -> None:
    features = pd.read_parquet(FEATURES_PATH)
    prices = pd.read_csv(PRICES_PATH)

    print("PRICE COVERAGE BY TARGET WEEK")
    print("-" * 65)

    summary = (
        features.groupby("target_week")
        .agg(
            total_rows=("item_id", "size"),
            missing_4w=("price_lag_4w", lambda x: x.isna().sum()),
            missing_8w=("price_lag_8w", lambda x: x.isna().sum()),
            available_4w=("price_lag_4w", lambda x: x.notna().sum()),
            available_8w=("price_lag_8w", lambda x: x.notna().sum()),
        )
    )

    summary["coverage_4w_pct"] = (
        summary["available_4w"] / summary["total_rows"] * 100
    )

    summary["coverage_8w_pct"] = (
        summary["available_8w"] / summary["total_rows"] * 100
    )

    print(summary.to_string())

    print("\nPRICE TABLE COVERAGE AT EACH CUTOFF")
    print("-" * 65)

    weekly_price_counts = (
        prices.groupby("wm_yr_wk")
        .agg(
            price_records=("sell_price", "size"),
            unique_items=("item_id", "nunique"),
            unique_stores=("store_id", "nunique"),
        )
    )

    for cutoff in sorted(features["cutoff_week"].unique()):
        print(f"\nCutoff week: {cutoff}")

        if cutoff in weekly_price_counts.index:
            print(weekly_price_counts.loc[cutoff].to_string())
        else:
            print("No price records found for this week.")

    print("\nOVERALL PRICE DATA")
    print("-" * 65)
    print("Total price records:", len(prices))

    unique_pairs = (
        prices[["item_id", "store_id"]]
        .drop_duplicates()
        .shape[0]
    )

    print("Unique item-store pairs:", unique_pairs)
    print("Unique price weeks:", prices["wm_yr_wk"].nunique())

if __name__ == "__main__":
    main()

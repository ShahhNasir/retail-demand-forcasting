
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

    prices["wm_yr_wk"] = pd.to_numeric(
        prices["wm_yr_wk"], errors="raise"
    ).astype("int64")

    # Find the first and last recorded price week for each item/store.
    price_history = (
        prices.groupby(["item_id", "store_id"])
        .agg(
            first_price_week=("wm_yr_wk", "min"),
            last_price_week=("wm_yr_wk", "max"),
        )
        .reset_index()
    )

    audit = features.merge(
        price_history,
        on=["item_id", "store_id"],
        how="left",
        validate="many_to_one",
    )

    def classify(row: pd.Series) -> str:
        if pd.notna(row["price_lag_4w"]):
            return "price_available"

        cutoff = row["cutoff_week"]

        if pd.isna(row["first_price_week"]):
            return "no_price_history"

        if cutoff < row["first_price_week"]:
            return "before_first_recorded_price"

        if cutoff > row["last_price_week"]:
            return "after_last_recorded_price"

        return "missing_within_price_history"

    audit["price_status"] = audit.apply(classify, axis=1)

    summary = (
        audit.groupby(["target_week", "price_status"])
        .size()
        .unstack(fill_value=0)
    )

    print("\nPRICE AVAILABILITY CLASSIFICATION")
    print("-" * 75)
    print(summary.to_string())

    print("\nTOTAL COUNTS")
    print("-" * 75)
    print(audit["price_status"].value_counts().to_string())

    print("\nCHECKING ITEM-STORE PAIRS WITHOUT PRICE HISTORY")
    print("-" * 75)
    print(
        "Pairs without price history:",
        int(audit["first_price_week"].isna().sum()),
    )


if __name__ == "__main__":
    main()

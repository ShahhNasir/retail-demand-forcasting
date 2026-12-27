
from pathlib import Path

import pandas as pd

from retail_forecasting.features.calendar_features import (
    build_weekly_calendar_features,
)
from retail_forecasting.features.lag_features import (
    build_lag_features,
)
from retail_forecasting.features.price_features import (
    build_price_features,
)

ROOT = Path(__file__).resolve().parents[1]

WEEKLY_SALES_INPUT = (
    ROOT / "data" / "processed" / "weekly_sales.parquet"
)
CALENDAR_INPUT = ROOT / "data" / "raw" / "calendar.csv"
SELL_PRICES_INPUT = ROOT / "data" / "raw" / "sell_prices.csv"
COVERAGE_INPUT = (
    ROOT / "data" / "processed" / "week_coverage_audit.csv"
)

OUTPUT = (
    ROOT / "data" / "processed" / "integrated_feature_sample.parquet"
)

TARGET_POSITIONS = [20, 21, 22]


def main() -> None:
    print("Loading datasets...")

    weekly_sales = pd.read_parquet(WEEKLY_SALES_INPUT)

    calendar = pd.read_csv(
        CALENDAR_INPUT,
        parse_dates=["date"],
    )

    sell_prices = pd.read_csv(SELL_PRICES_INPUT)

    coverage = pd.read_csv(COVERAGE_INPUT)

    weekly_columns = [
        column
        for column in weekly_sales.columns
        if column.startswith("week_")
    ]

    print("Weekly sales shape:", weekly_sales.shape)

    # Check selected target weeks for complete sales coverage.
    incomplete_weeks = set(
        coverage.loc[
            ~coverage["is_seven_day_week"],
            "wm_yr_wk",
        ].astype(str)
    )

    selected_weeks = [
        weekly_columns[position]
        for position in TARGET_POSITIONS
    ]

    for week in selected_weeks:
        week_id = week.removeprefix("week_")

        if week_id in incomplete_weeks:
            raise ValueError(
                f"Selected target week {week} is incomplete."
            )

    print("Selected target weeks:", selected_weeks)

    print("\nBuilding historical sales features...")

    sales_features = build_lag_features(
        weekly_sales=weekly_sales,
        target_positions=TARGET_POSITIONS,
    )

    print("Building calendar features...")

    calendar_features = build_weekly_calendar_features(
        calendar
    )

    print("Building price features...")

    price_features = build_price_features(
        sell_prices=sell_prices,
        weekly_sales=weekly_sales,
        target_positions=TARGET_POSITIONS,
    )

    print("\nIntegrating feature groups...")

    integrated = sales_features.merge(
        calendar_features,
        left_on="target_week",
        right_on="week_id",
        how="left",
        validate="many_to_one",
    )

    integrated = integrated.drop(columns=["week_id"])

    integrated = integrated.merge(
        price_features,
        on=[
            "item_id",
            "store_id",
            "target_position",
            "target_week",
        ],
        how="left",
        validate="one_to_one",
        suffixes=("", "_price"),
    )

    # Validate expected row count.
    expected_rows = (
        len(weekly_sales) * len(TARGET_POSITIONS)
    )

    if len(integrated) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows, "
            f"received {len(integrated)}."
        )

    # Validate calendar join.
    if integrated["month"].isna().any():
        raise ValueError(
            "Calendar features are missing for some target weeks."
        )

    # Validate targets.
    if integrated["target_sales"].isna().any():
        raise ValueError("Target sales contains missing values.")

    # Validate row uniqueness.
    if integrated.duplicated(
        ["item_id", "store_id", "target_week"]
    ).any():
        raise ValueError(
            "Duplicate item/store/target-week records found."
        )

    # Validate price information cutoff.
    target_week_numbers = (
        integrated["target_week"]
        .str.removeprefix("week_")
        .astype(int)
    )

    if not (integrated["cutoff_week"] < target_week_numbers).all():
        raise ValueError(
            "Price features violate the historical cutoff."
        )

    # Save integrated dataset.
    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    integrated.to_parquet(
        OUTPUT,
        index=False,
    )

    print("\nINTEGRATION SUMMARY")
    print("-------------------")
    print(f"Rows: {len(integrated):,}")
    print(f"Columns: {len(integrated.columns)}")

    print(
        "Unique target weeks:",
        integrated["target_week"].nunique(),
    )

    print(
        "Missing four-week prices:",
        f"{integrated['price_lag_4w'].isna().sum():,}",
    )

    print(
        "Missing eight-week prices:",
        f"{integrated['price_lag_8w'].isna().sum():,}",
    )

    print("\nFeature columns:")
    print(integrated.columns.tolist())

    print("\nSample records:")
    print(integrated.head(5).to_string(index=False))

    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()

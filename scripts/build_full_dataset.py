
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

OUTPUT_ROOT = ROOT / "data" / "processed" / "model_dataset"

MIN_TARGET_POSITION = 13
VALIDATION_WEEKS = 8


def main() -> None:
    print("Loading weekly sales...")

    weekly_sales = pd.read_parquet(WEEKLY_SALES_INPUT)

    weekly_columns = [
        column
        for column in weekly_sales.columns
        if column.startswith("week_")
    ]

    print("Loading calendar...")

    calendar = pd.read_csv(
        CALENDAR_INPUT,
        parse_dates=["date"],
    )

    print("Building weekly calendar features...")

    calendar_features = build_weekly_calendar_features(
        calendar
    )

    print("Loading prices...")

    sell_prices = pd.read_csv(SELL_PRICES_INPUT)

    sell_prices["wm_yr_wk"] = pd.to_numeric(
        sell_prices["wm_yr_wk"],
        errors="raise",
    ).astype("int64")

    # Group once, rather than scanning the full price table
    # for every target week.
    print("Indexing price records by week...")

    price_by_week = {
        int(week): group
        for week, group in sell_prices.groupby(
            "wm_yr_wk",
            sort=False,
        )
    }

    print("Loading week coverage audit...")

    coverage = pd.read_csv(COVERAGE_INPUT)

    complete_weeks = set(
        coverage.loc[
            coverage["is_seven_day_week"],
            "wm_yr_wk",
        ].astype(int)
    )

    last_target_position = len(weekly_columns) - 1

    all_positions = list(
        range(
            MIN_TARGET_POSITION,
            last_target_position + 1,
        )
    )

    eligible_positions = [
        position
        for position in all_positions
        if int(
            weekly_columns[position].removeprefix("week_")
        ) in complete_weeks
    ]

    if len(eligible_positions) <= VALIDATION_WEEKS:
        raise ValueError("Not enough eligible weeks for the split.")

    validation_positions = eligible_positions[-VALIDATION_WEEKS:]

    training_positions = eligible_positions[:-VALIDATION_WEEKS]

    print("\nDATASET SPLIT")
    print("-------------------------")
    print("Training weeks:", len(training_positions))
    print("Validation weeks:", len(validation_positions))
    print("First training target:", weekly_columns[training_positions[0]])
    print("Last training target:", weekly_columns[training_positions[-1]])
    print("First validation target:", weekly_columns[validation_positions[0]])
    print("Last validation target:", weekly_columns[validation_positions[-1]])

    # Prevent accidental mixing with a previous incomplete run.
    if OUTPUT_ROOT.exists() and any(
        OUTPUT_ROOT.rglob("*.parquet")
    ):
        raise FileExistsError(
            f"Dataset output already contains Parquet files: {OUTPUT_ROOT}. "
            "Move or remove the previous generated dataset before rebuilding."
        )

    training_dir = OUTPUT_ROOT / "train"
    validation_dir = OUTPUT_ROOT / "validation"

    training_dir.mkdir(parents=True, exist_ok=True)
    validation_dir.mkdir(parents=True, exist_ok=True)

    manifest_records = []

    def process_week(position: int, split: str) -> None:
        target_week = weekly_columns[position]

        cutoff_week = int(
            weekly_columns[position - 4].removeprefix("week_")
        )

        older_week = int(
            weekly_columns[position - 8].removeprefix("week_")
        )

        print(f"\nProcessing {target_week} [{split}]")

        # Historical sales features.
        sales_features = build_lag_features(
            weekly_sales=weekly_sales,
            target_positions=[position],
        )

        # Calendar features for the target week.
        integrated = sales_features.merge(
            calendar_features,
            left_on="target_week",
            right_on="week_id",
            how="left",
            validate="many_to_one",
        ).drop(columns=["week_id"])

        # Select only the two relevant price weeks.
        price_frames = [
            price_by_week[week]
            for week in [cutoff_week, older_week]
            if week in price_by_week
        ]

        if price_frames:
            relevant_prices = pd.concat(
                price_frames,
                ignore_index=True,
            )
        else:
            relevant_prices = pd.DataFrame(
                columns=[
                    "item_id",
                    "store_id",
                    "wm_yr_wk",
                    "sell_price",
                ]
            )

        price_features = build_price_features(
            sell_prices=relevant_prices,
            weekly_sales=weekly_sales,
            target_positions=[position],
        )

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

        # Integrity checks.
        expected_rows = len(weekly_sales)

        if len(integrated) != expected_rows:
            raise ValueError(
                f"{target_week}: expected {expected_rows} rows, "
                f"got {len(integrated)}."
            )

        if integrated["month"].isna().any():
            raise ValueError(
                f"{target_week}: missing calendar features."
            )

        if integrated["target_sales"].isna().any():
            raise ValueError(
                f"{target_week}: missing target sales."
            )

        if integrated.duplicated(
            ["item_id", "store_id", "target_week"]
        ).any():
            raise ValueError(
                f"{target_week}: duplicate item/store/target records."
            )

        if not integrated["cutoff_week"].eq(cutoff_week).all():
            raise ValueError(
                f"{target_week}: incorrect price cutoff."
            )

        if not integrated["older_price_week"].eq(older_week).all():
            raise ValueError(
                f"{target_week}: incorrect older price week."
            )

        output_dir = (
            training_dir if split == "train" else validation_dir
        )

        output_path = output_dir / f"{target_week}.parquet"

        integrated.to_parquet(
            output_path,
            index=False,
            compression="snappy",
        )

        manifest_records.append(
            {
                "target_position": position,
                "target_week": target_week,
                "split": split,
                "rows": len(integrated),
                "columns": len(integrated.columns),
                "missing_price_4w": int(
                    integrated["price_lag_4w"].isna().sum()
                ),
                "missing_price_8w": int(
                    integrated["price_lag_8w"].isna().sum()
                ),
                "file": str(output_path.relative_to(ROOT)),
            }
        )

        print(
            f"Saved {target_week}: "
            f"{len(integrated):,} rows, "
            f"{len(integrated.columns)} columns"
        )

    for position in training_positions:
        process_week(position, "train")

    for position in validation_positions:
        process_week(position, "validation")

    manifest = pd.DataFrame(manifest_records)

    manifest_path = OUTPUT_ROOT / "manifest.csv"

    manifest.to_csv(
        manifest_path,
        index=False,
    )

    print("\nFINAL DATASET SUMMARY")
    print("-------------------------")
    print("Training records:", manifest.loc[
        manifest["split"] == "train", "rows"
    ].sum())

    print("Validation records:", manifest.loc[
        manifest["split"] == "validation", "rows"
    ].sum())

    print("Total records:", manifest["rows"].sum())
    print("Total files:", len(manifest))
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    main()

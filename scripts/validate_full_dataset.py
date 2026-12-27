
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

WEEKLY_SALES_PATH = (
    ROOT / "data" / "processed" / "weekly_sales.parquet"
)
DATASET_ROOT = ROOT / "data" / "processed" / "model_dataset"
MANIFEST_PATH = DATASET_ROOT / "manifest.csv"

EXPECTED_ROWS_PER_WEEK = 30_490
EXPECTED_COLUMNS = 38

REQUIRED_COLUMNS = {
    "id",
    "item_id",
    "store_id",
    "target_position",
    "target_week",
    "target_sales",
    "lag_4",
    "lag_5",
    "lag_8",
    "lag_13",
    "rolling_mean_4",
    "rolling_mean_8",
    "price_lag_4w",
    "price_lag_8w",
    "price_available_at_cutoff",
    "price_available_8w",
    "month",
    "quarter",
    "year",
    "iso_week",
}


def main() -> None:
    print("Loading manifest...")

    manifest = pd.read_csv(MANIFEST_PATH)

    weekly_sales = pd.read_parquet(WEEKLY_SALES_PATH)
    weekly_sales_index = weekly_sales.set_index("id")

    weekly_columns = [
        column
        for column in weekly_sales.columns
        if column.startswith("week_")
    ]

    errors = []
    total_rows = 0
    total_files = 0

    expected_train_positions = list(range(13, 265))
    expected_validation_positions = list(range(265, 273))

    train_positions = sorted(
        manifest.loc[
            manifest["split"] == "train",
            "target_position",
        ].tolist()
    )

    validation_positions = sorted(
        manifest.loc[
            manifest["split"] == "validation",
            "target_position",
        ].tolist()
    )

    if train_positions != expected_train_positions:
        errors.append("Training positions do not match expected split.")

    if validation_positions != expected_validation_positions:
        errors.append("Validation positions do not match expected split.")

    if len(manifest) != 260:
        errors.append(
            f"Expected 260 manifest entries, got {len(manifest)}."
        )

    print("\nChecking individual Parquet files...")

    for record in manifest.itertuples(index=False):
        path = ROOT / record.file

        if not path.exists():
            errors.append(f"Missing file: {path}")
            continue

        frame = pd.read_parquet(path)
        total_files += 1
        total_rows += len(frame)

        target_week = record.target_week
        position = int(record.target_position)

        if len(frame) != EXPECTED_ROWS_PER_WEEK:
            errors.append(
                f"{target_week}: unexpected row count {len(frame)}."
            )

        if len(frame.columns) != EXPECTED_COLUMNS:
            errors.append(
                f"{target_week}: unexpected column count "
                f"{len(frame.columns)}."
            )

        missing_columns = REQUIRED_COLUMNS - set(frame.columns)

        if missing_columns:
            errors.append(
                f"{target_week}: missing columns {sorted(missing_columns)}."
            )
            continue

        if frame["id"].duplicated().any():
            errors.append(f"{target_week}: duplicate IDs found.")

        if frame.duplicated(
            ["item_id", "store_id", "target_week"]
        ).any():
            errors.append(f"{target_week}: duplicate target records.")

        if not frame["target_week"].eq(target_week).all():
            errors.append(f"{target_week}: inconsistent target week.")

        if not frame["target_position"].eq(position).all():
            errors.append(f"{target_week}: inconsistent target position.")

        # Verify target sales against the original weekly dataset.
        expected_target = weekly_sales_index.loc[
            frame["id"], target_week
        ].to_numpy(dtype=np.float64)

        actual_target = frame["target_sales"].to_numpy(
            dtype=np.float64
        )

        if not np.allclose(
            expected_target,
            actual_target,
            rtol=0,
            atol=1e-6,
        ):
            errors.append(f"{target_week}: target sales mismatch.")

        # Verify historical lag features against original sales.
        for lag in [4, 5, 8, 13]:
            feature_name = f"lag_{lag}"
            source_week = weekly_columns[position - lag]

            expected_values = weekly_sales_index.loc[
                frame["id"], source_week
            ].to_numpy(dtype=np.float64)

            actual_values = frame[feature_name].to_numpy(
                dtype=np.float64
            )

            if not np.allclose(
                expected_values,
                actual_values,
                rtol=0,
                atol=1e-6,
            ):
                errors.append(
                    f"{target_week}: {feature_name} mismatch."
                )

        # Verify four- and eight-week price cutoffs.
        expected_cutoff = int(
            weekly_columns[position - 4].removeprefix("week_")
        )
        expected_older = int(
            weekly_columns[position - 8].removeprefix("week_")
        )

        if not frame["cutoff_week"].eq(expected_cutoff).all():
            errors.append(f"{target_week}: incorrect four-week cutoff.")

        if not frame["older_price_week"].eq(expected_older).all():
            errors.append(f"{target_week}: incorrect eight-week cutoff.")

        # Check availability indicators against actual missingness.
        expected_available_4w = (
            frame["price_lag_4w"].notna().astype("int8")
        )

        expected_available_8w = (
            frame["price_lag_8w"].notna().astype("int8")
        )

        if not frame["price_available_at_cutoff"].equals(
            expected_available_4w
        ):
            errors.append(
                f"{target_week}: four-week availability mismatch."
            )

        if not frame["price_available_8w"].equals(
            expected_available_8w
        ):
            errors.append(
                f"{target_week}: eight-week availability mismatch."
            )

        if frame["target_sales"].isna().any():
            errors.append(f"{target_week}: missing target sales.")

        if (frame["target_sales"] < 0).any():
            errors.append(f"{target_week}: negative target sales.")

        if frame["month"].isna().any():
            errors.append(f"{target_week}: missing calendar features.")

        if not frame["calendar_days"].eq(7).all():
            errors.append(f"{target_week}: incomplete calendar week.")

        print(f"Validated {target_week} [{record.split}]")

    print("\nDATASET VALIDATION SUMMARY")
    print("-" * 55)
    print("Files validated:", total_files)
    print("Rows validated:", f"{total_rows:,}")
    print("Training weeks:", len(train_positions))
    print("Validation weeks:", len(validation_positions))

    if errors:
        print("\nVALIDATION ERRORS")
        for error in errors:
            print("-", error)

        raise SystemExit(
            f"\nDataset validation failed: {len(errors)} error(s)."
        )

    if total_rows != 7_927_400:
        raise SystemExit(
            f"Unexpected total row count: {total_rows:,}"
        )

    print("\nALL DATASET VALIDATION CHECKS PASSED.")


if __name__ == "__main__":
    main()

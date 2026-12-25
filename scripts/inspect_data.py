
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

REQUIRED_FILES = [
    "sales_train_validation.csv",
    "calendar.csv",
    "sell_prices.csv",
]


def validate_files() -> None:
    """Verify that all required dataset files exist."""

    missing_files = [
        filename
        for filename in REQUIRED_FILES
        if not (RAW_DATA_DIR / filename).exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            f"Missing dataset files: {missing_files}\n"
            f"Expected directory: {RAW_DATA_DIR}"
        )


def inspect_sales() -> None:
    """Inspect the structure of the sales dataset."""

    path = RAW_DATA_DIR / "sales_train_validation.csv"

    df = pd.read_csv(path, nrows=5)

    metadata_columns = [
        "id",
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
    ]

    missing = set(metadata_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing sales columns: {missing}")

    day_columns = [
        column for column in df.columns
        if column.startswith("d_")
    ]

    print("\n========== SALES DATA ==========")
    print(f"Preview shape: {df.shape}")
    print(f"Identification columns: {metadata_columns}")
    print(f"Number of daily columns: {len(day_columns)}")
    print(f"First day: {day_columns[0]}")
    print(f"Last day: {day_columns[-1]}")

    print("\nSample records:")
    print(df[metadata_columns + day_columns[:5]].to_string(index=False))


def inspect_calendar() -> None:
    """Inspect the calendar dataset."""

    path = RAW_DATA_DIR / "calendar.csv"

    df = pd.read_csv(path, nrows=5)

    print("\n========== CALENDAR DATA ==========")
    print(f"Preview shape: {df.shape}")
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nSample records:")
    print(df.to_string(index=False))


def inspect_prices() -> None:
    """Inspect the weekly pricing dataset."""

    path = RAW_DATA_DIR / "sell_prices.csv"

    df = pd.read_csv(path, nrows=5)

    print("\n========== PRICE DATA ==========")
    print(f"Preview shape: {df.shape}")
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nSample records:")
    print(df.to_string(index=False))


def main() -> None:
    validate_files()

    print("All required dataset files are available.")

    inspect_sales()
    inspect_calendar()
    inspect_prices()

    print("\nDataset inspection completed.")


if __name__ == "__main__":
    main()

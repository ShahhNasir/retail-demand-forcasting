
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw" / "sales_train_validation.csv"

PROCESSED = (
    ROOT / "data" / "processed" / "weekly_sales.parquet"
)


def main():
    print("Loading original sales...")

    original = pd.read_csv(RAW)

    day_columns = [
        col for col in original.columns
        if col.startswith("d_")
    ]

    original_total = original[day_columns].sum().sum()

    print("Loading weekly sales...")

    weekly = pd.read_parquet(PROCESSED)

    weekly_columns = [
        col for col in weekly.columns
        if col.startswith("week_")
    ]

    processed_total = weekly[weekly_columns].sum().sum()

    print(f"Original total sales: {original_total:,}")
    print(f"Processed total sales: {processed_total:,}")

    difference = abs(original_total - processed_total)

    print(f"Difference: {difference:,}")

    assert difference == 0, "Sales totals do not match!"

    print("\nSUCCESS: Total sales preserved.")


if __name__ == "__main__":
    main()

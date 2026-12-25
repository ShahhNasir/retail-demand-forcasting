
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "weekly_sales.parquet"


def main() -> None:
    df = pd.read_parquet(DATA_PATH)

    identifier_columns = [
        "id",
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
    ]

    weekly_columns = [
        column for column in df.columns
        if column.startswith("week_")
    ]

    print("WEEKLY SALES DATASET")
    print("====================")

    print(f"Rows: {len(df):,}")
    print(f"Weekly observations: {len(weekly_columns):,}")

    print("\nUnique products:", df["item_id"].nunique())
    print("Unique stores:", df["store_id"].nunique())

    print("\nMissing values:")
    print(df.isna().sum().sum())

    print("\nSample records:")
    print(
        df[
            identifier_columns + weekly_columns[:5]
        ].head().to_string(index=False)
    )

    print("\nWeekly sales statistics:")
    print(
        df[weekly_columns]
        .describe()
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()

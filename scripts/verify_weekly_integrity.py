from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "weekly_sales.parquet"


def main():
    df = pd.read_parquet(DATA_PATH)

    assert len(df) == 30490, "Unexpected number of rows!"

    assert df["id"].is_unique, "Duplicate IDs found!"

    assert not df[["item_id", "store_id"]].isna().any().any()

    assert not df.duplicated(
        ["item_id", "store_id"]
    ).any(), "Duplicate product-store pairs found!"

    weekly_columns = [
        column for column in df.columns
        if column.startswith("week_")
    ]

    assert len(weekly_columns) > 0

    assert (df[weekly_columns] >= 0).all().all()

    print("All weekly dataset integrity checks passed.")

    print(f"Rows: {len(df):,}")
    print(f"Weekly columns: {len(weekly_columns):,}")
    print(f"Unique products: {df['item_id'].nunique():,}")
    print(f"Unique stores: {df['store_id'].nunique():,}")


if __name__ == "__main__":
    main()
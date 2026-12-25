
from pathlib import Path

from retail_forecasting.data.preprocessing import (
    aggregate_daily_sales_to_weekly,
    load_calendar_data,
    load_sales_data,
    save_weekly_sales,
)

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"

OUTPUT = (
    ROOT
    / "data"
    / "processed"
    / "weekly_sales.parquet"
)


def main() -> None:
    print("Loading sales data...")

    sales = load_sales_data(
        RAW / "sales_train_validation.csv"
    )

    print(f"Sales rows: {len(sales):,}")

    print("Loading calendar data...")

    calendar = load_calendar_data(
        RAW / "calendar.csv"
    )

    print(f"Calendar rows: {len(calendar):,}")

    print("Aggregating daily sales into weekly sales...")

    weekly_sales = aggregate_daily_sales_to_weekly(
        sales,
        calendar,
    )

    print("\nWeekly dataset created.")

    print(f"Rows: {len(weekly_sales):,}")
    print(f"Columns: {len(weekly_sales.columns):,}")

    print("\nSample records:")

    print(weekly_sales.head())

    print("\nSaving Parquet file...")

    save_weekly_sales(
        weekly_sales,
        OUTPUT,
    )

    print(f"\nSaved successfully: {OUTPUT}")


if __name__ == "__main__":
    main()

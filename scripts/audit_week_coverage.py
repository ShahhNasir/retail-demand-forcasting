
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SALES_PATH = PROJECT_ROOT / "data/raw/sales_train_validation.csv"
CALENDAR_PATH = PROJECT_ROOT / "data/raw/calendar.csv"
OUTPUT_PATH = PROJECT_ROOT / "data/processed/week_coverage_audit.csv"


def main() -> None:
    print("Reading sales CSV header...")

    # Read only column names, not the entire sales dataset.
    sales_header = pd.read_csv(SALES_PATH, nrows=0)

    day_columns = [
        column
        for column in sales_header.columns
        if column.startswith("d_")
    ]

    if not day_columns:
        raise ValueError("No daily sales columns found.")

    print(f"Observed sales days: {len(day_columns)}")

    print("Reading calendar mapping...")

    calendar = pd.read_csv(
        CALENDAR_PATH,
        usecols=["d", "date", "wm_yr_wk"],
        parse_dates=["date"],
    )

    observed_calendar = calendar[
        calendar["d"].isin(day_columns)
    ].copy()

    if observed_calendar["d"].nunique() != len(day_columns):
        raise ValueError(
            "Some sales day columns are missing from the calendar."
        )

    full_week_counts = (
        calendar.groupby("wm_yr_wk")
        .agg(
            full_calendar_days=("d", "nunique"),
        )
    )

    observed_week_counts = (
        observed_calendar.groupby("wm_yr_wk")
        .agg(
            observed_sales_days=("d", "nunique"),
            first_observed_date=("date", "min"),
            last_observed_date=("date", "max"),
        )
    )

    audit = full_week_counts.join(
        observed_week_counts,
        how="inner",
    ).reset_index()

    audit["is_complete_week"] = (
        audit["observed_sales_days"]
        == audit["full_calendar_days"]
    )

    audit["is_seven_day_week"] = (
        audit["observed_sales_days"] == 7
    )

    audit = audit.sort_values("wm_yr_wk").reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(OUTPUT_PATH, index=False)

    print("\nWEEK COVERAGE SUMMARY")
    print("---------------------")
    print(f"Total observed weeks: {len(audit)}")
    print(
        "Complete seven-day weeks:",
        int(audit["is_seven_day_week"].sum()),
    )
    print(
        "Partial weeks:",
        int((~audit["is_seven_day_week"]).sum()),
    )

    print("\nPartial weeks:")
    print(
        audit.loc[
            ~audit["is_seven_day_week"],
            [
                "wm_yr_wk",
                "observed_sales_days",
                "full_calendar_days",
                "first_observed_date",
                "last_observed_date",
            ],
        ].to_string(index=False)
    )

    print(f"\nAudit saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()


from __future__ import annotations

from pathlib import Path

import pandas as pd

IDENTIFIER_COLUMNS = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
]


def load_sales_data(path: Path) -> pd.DataFrame:
    """Load sales data using memory-conscious numeric types."""

    header = pd.read_csv(path, nrows=0)

    day_columns = [
        column for column in header.columns
        if column.startswith("d_")
    ]

    dtype_map = {
        column: "uint32"
        for column in day_columns
    }

    return pd.read_csv(path, dtype=dtype_map)


def load_calendar_data(path: Path) -> pd.DataFrame:
    """Load and validate calendar information."""

    calendar = pd.read_csv(
        path,
        parse_dates=["date"],
    )

    required = ["d", "date", "wm_yr_wk"]

    missing = set(required) - set(calendar.columns)

    if missing:
        raise ValueError(
            f"Missing calendar columns: {missing}"
        )

    if calendar["d"].duplicated().any():
        raise ValueError("Duplicate calendar day identifiers found.")

    return calendar


def aggregate_daily_sales_to_weekly(
    sales: pd.DataFrame,
    calendar: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate daily sales using actual M5 calendar week identifiers.

    Each output row represents one product-store combination.
    """

    missing_identifiers = (
        set(IDENTIFIER_COLUMNS) - set(sales.columns)
    )

    if missing_identifiers:
        raise ValueError(
            f"Missing sales identifiers: {missing_identifiers}"
        )

    day_columns = [
        column for column in sales.columns
        if column.startswith("d_")
    ]

    if not day_columns:
        raise ValueError("No daily sales columns found.")

    if len(day_columns) != len(set(day_columns)):
        raise ValueError("Duplicate daily column names found.")

    calendar_mapping = calendar.set_index("d")

    missing_days = set(day_columns) - set(calendar_mapping.index)

    if missing_days:
        raise ValueError(
            f"Calendar is missing {len(missing_days)} sales days."
        )

    week_ids = (
        calendar_mapping.loc[day_columns, "wm_yr_wk"]
        .to_numpy()
    )

    if pd.isna(week_ids).any():
        raise ValueError("Missing calendar week identifiers found.")

    if sales[IDENTIFIER_COLUMNS].isna().any().any():
        raise ValueError("Missing sales identifiers found.")

    if sales["id"].duplicated().any():
        raise ValueError("Duplicate product-store IDs found.")

    # Transpose daily sales, group by actual calendar week,
    # sum daily observations, and transpose back.
    weekly_sales = (
        sales[day_columns]
        .T
        .groupby(week_ids, sort=False)
        .sum()
        .T
    )

    weekly_sales.columns = [
        f"week_{week_id}"
        for week_id in weekly_sales.columns
    ]

    weekly_sales = weekly_sales.reset_index(drop=True)

    metadata = sales[IDENTIFIER_COLUMNS].reset_index(drop=True)

    result = pd.concat(
        [metadata, weekly_sales],
        axis=1,
    )

    return result


def save_weekly_sales(
    weekly_sales: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save the weekly sales dataset in Parquet format."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    weekly_sales.to_parquet(
        output_path,
        index=False,
        engine="pyarrow",
        compression="snappy",
    )

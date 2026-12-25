from __future__ import annotations

from typing import Any

import pandas as pd


def audit_sales(df: pd.DataFrame) -> dict[str, Any]:
    """Audit the historical sales dataset."""

    day_column = [
        column for column in df.columns
        if column.startswith("d_")
    ]

    identifier_columns = [
        "id",
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
    ]

    missing_columns = (
        set(identifier_columns + day_column) - set(df.columns)

    )

    if missing_columns:
        raise ValueError(
            
            f"Sales dataset is missing columns: {missing_columns}"

        )

    sales_values = df[day_column]

    return {
        "rows": len(df),
        "daily_columns": len(day_column),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_ids": int(df["id"].duplicated().sum()),
        "duplicate_item_store_pairs": int(
            df.duplicated(["item_id", "store_id"]).sum()
        ),
        "negative_sales": int((sales_values < 0).sum().sum()),
        "zero_sales_cells": int((sales_values == 0).sum().sum()),
        "total_sales": int(sales_values.sum().sum()),
        "unique_items": int(df["item_id"].nunique()),
        "unique_stores": int(df["store_id"].nunique()),
    }



def audit_calendar(df: pd.DataFrame) -> dict[str, Any]:
    """Audit calendar dates and day identifiers."""

    required = ["d", "date", "wm_yr_wk"]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Calendar dataset is missing columns: {missing}"
        )

    dates = pd.to_datetime(df["date"], errors="coerce")

    valid_dates = dates.dropna().sort_values()

    if len(valid_dates) > 1:
        date_differences = valid_dates.diff().dropna()

        nonconsecutive_dates = int(
            (date_differences != pd.Timedelta(days=1)).sum()
        )
    else:
        nonconsecutive_dates = 0

    return {
        "rows": len(df),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_day_ids": int(df["d"].duplicated().sum()),
        "duplicate_dates": int(dates.duplicated().sum()),
        "invalid_dates": int(dates.isna().sum()),
        "nonconsecutive_date_intervals": nonconsecutive_dates,
        "unique_weeks": int(df["wm_yr_wk"].nunique()),
        "first_date": str(dates.min().date()) if dates.notna().any() else None,
        "last_date": str(dates.max().date()) if dates.notna().any() else None,
    }


def audit_prices(df: pd.DataFrame) -> dict[str, Any]:
    """Audit weekly product prices."""

    required = [
        "store_id",
        "item_id",
        "wm_yr_wk",
        "sell_price",
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Price dataset is missing columns: {missing}"
        )

    return {
        "rows": len(df),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_keys": int(
            df.duplicated(
                ["store_id", "item_id", "wm_yr_wk"]
            ).sum()
        ),
        "zero_prices": int((df["sell_price"] == 0).sum()),
        "negative_prices": int((df["sell_price"] < 0).sum()),
        "unique_items": int(df["item_id"].nunique()),
        "unique_stores": int(df["store_id"].nunique()),
        "unique_weeks": int(df["wm_yr_wk"].nunique()),
    }


def audit_relationships(
    sales: pd.DataFrame,
    calendar: pd.DataFrame,
    prices: pd.DataFrame,
) -> dict[str, Any]:
    """Validate relationships between the three datasets."""

    day_columns = {
        column for column in sales.columns
        if column.startswith("d_")
    }

    calendar_days = set(calendar["d"])

    sales_pairs = set(
        zip(sales["item_id"], sales["store_id"])
    )

    price_pairs = set(
        zip(prices["item_id"], prices["store_id"])
    )

    return {
        "sales_days_missing_from_calendar": len(
            day_columns - calendar_days
        ),
        "calendar_days_without_sales": len(
            calendar_days - day_columns
        ),
        "sales_item_store_pairs_without_prices": len(
            sales_pairs - price_pairs
        ),
        "price_item_store_pairs_without_sales": len(
            price_pairs - sales_pairs
        ),
    }

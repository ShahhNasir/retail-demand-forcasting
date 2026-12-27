
from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = [
    "date",
    "wm_yr_wk",
    "event_name_1",
    "event_name_2",
    "snap_CA",
    "snap_TX",
    "snap_WI",
]

SNAP_COLUMNS = ["snap_CA", "snap_TX", "snap_WI"]


def build_weekly_calendar_features(
    calendar: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build one calendar feature row per M5 calendar week.

    Calendar features describe the target week and are known
    independently of its realized sales.
    """
    missing = set(REQUIRED_COLUMNS) - set(calendar.columns)

    if missing:
        raise ValueError(
            f"Calendar data is missing required columns: {sorted(missing)}"
        )

    data = calendar[REQUIRED_COLUMNS].copy()

    data["date"] = pd.to_datetime(data["date"], errors="raise")

    if data["date"].isna().any():
        raise ValueError("Calendar dates cannot contain missing values.")

    if data["wm_yr_wk"].isna().any():
        raise ValueError("Calendar week identifiers cannot be missing.")

    if data["date"].duplicated().any():
        raise ValueError("Calendar contains duplicate dates.")

    for column in SNAP_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="raise")

        if data[column].isna().any():
            raise ValueError(f"{column} contains missing values.")

        if not data[column].isin([0, 1]).all():
            raise ValueError(f"{column} must contain only 0 or 1.")

    # Identify dates containing at least one event.
    event_columns = ["event_name_1", "event_name_2"]

    data["has_event_day"] = data[event_columns].notna().any(axis=1)

    # Count event entries on each date.
    data["event_count_day"] = data[event_columns].notna().sum(axis=1)

    # Aggregate daily calendar information to weekly grain.
    weekly = (
        data.groupby("wm_yr_wk", sort=True)
        .agg(
            week_start_date=("date", "min"),
            week_end_date=("date", "max"),
            calendar_days=("date", "nunique"),
            event_days=("has_event_day", "sum"),
            event_count=("event_count_day", "sum"),
            snap_days_CA=("snap_CA", "sum"),
            snap_days_TX=("snap_TX", "sum"),
            snap_days_WI=("snap_WI", "sum"),
        )
        .reset_index()
    )

    weekly["month"] = weekly["week_start_date"].dt.month
    weekly["quarter"] = weekly["week_start_date"].dt.quarter
    weekly["year"] = weekly["week_start_date"].dt.year
    weekly["iso_week"] = (
        weekly["week_start_date"].dt.isocalendar().week.astype(int)
    )

    weekly["has_event"] = (weekly["event_days"] > 0).astype("int8")

    # Match the identifiers used by the weekly sales dataset.
    weekly["week_id"] = "week_" + weekly["wm_yr_wk"].astype(str)

    return weekly

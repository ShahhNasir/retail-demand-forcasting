
import pandas as pd
import pytest

from retail_forecasting.features.calendar_features import (
    build_weekly_calendar_features,
)


def test_build_weekly_calendar_features():
    calendar = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=7),
            "wm_yr_wk": [202401] * 7,
            "event_name_1": [
                None, None, "Event A", None, None, None, None
            ],
            "event_name_2": [
                None, None, None, None, None, None, None
            ],
            "snap_CA": [1, 1, 1, 0, 0, 0, 0],
            "snap_TX": [0, 0, 0, 1, 1, 0, 0],
            "snap_WI": [0, 0, 0, 0, 0, 1, 1],
        }
    )

    result = build_weekly_calendar_features(calendar)

    assert len(result) == 1

    row = result.iloc[0]

    assert row["week_id"] == "week_202401"
    assert row["calendar_days"] == 7
    assert row["month"] == 1
    assert row["quarter"] == 1
    assert row["year"] == 2024

    assert row["has_event"] == 1
    assert row["event_days"] == 1
    assert row["event_count"] == 1

    assert row["snap_days_CA"] == 3
    assert row["snap_days_TX"] == 2
    assert row["snap_days_WI"] == 2


def test_missing_required_column_is_rejected():
    calendar = pd.DataFrame(
        {"date": ["2024-01-01"]}
    )

    with pytest.raises(ValueError, match="missing required columns"):
        build_weekly_calendar_features(calendar)


def test_non_binary_snap_values_are_rejected():
    calendar = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=2),
            "wm_yr_wk": [202401, 202401],
            "event_name_1": [None, None],
            "event_name_2": [None, None],
            "snap_CA": [0, 2],
            "snap_TX": [0, 0],
            "snap_WI": [0, 0],
        }
    )

    with pytest.raises(ValueError, match="only 0 or 1"):
        build_weekly_calendar_features(calendar)

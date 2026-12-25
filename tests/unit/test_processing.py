
import pandas as pd

from retail_forecasting.data.preprocessing import (
    aggregate_daily_sales_to_weekly,
)


def test_daily_sales_are_aggregated_by_calendar_week():
    sales = pd.DataFrame({
        "id": ["ITEM1_CA1"],
        "item_id": ["ITEM1"],
        "dept_id": ["FOODS_1"],
        "cat_id": ["FOODS"],
        "store_id": ["CA1"],
        "state_id": ["CA"],
        "d_1": [5],
        "d_2": [3],
        "d_3": [4],
        "d_4": [6],
    })

    calendar = pd.DataFrame({
        "d": ["d_1", "d_2", "d_3", "d_4"],
        "date": pd.to_datetime([
            "2011-01-29",
            "2011-01-30",
            "2011-01-31",
            "2011-02-01",
        ]),
        "wm_yr_wk": [11101, 11101, 11101, 11102],
    })

    result = aggregate_daily_sales_to_weekly(
        sales,
        calendar,
    )

    assert len(result) == 1

    assert result.loc[0, "week_11101"] == 12
    assert result.loc[0, "week_11102"] == 6

    assert (
        result["week_11101"].sum()
        + result["week_11102"].sum()
    ) == sales[["d_1", "d_2", "d_3", "d_4"]].sum().sum()


def test_missing_calendar_days_raise_error():
    sales = pd.DataFrame({
        "id": ["ITEM1_CA1"],
        "item_id": ["ITEM1"],
        "dept_id": ["FOODS_1"],
        "cat_id": ["FOODS"],
        "store_id": ["CA1"],
        "state_id": ["CA"],
        "d_1": [5],
    })

    calendar = pd.DataFrame({
        "d": [],
        "date": [],
        "wm_yr_wk": [],
    })

    try:
        aggregate_daily_sales_to_weekly(sales, calendar)
    except ValueError as exc:
        assert "Calendar is missing" in str(exc)
    else:
        raise AssertionError("Expected ValueError was not raised.")

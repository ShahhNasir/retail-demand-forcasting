import pandas as pd

from retail_forecasting.data.quality import (
    audit_calendar,
    audit_prices,
    audit_relationships,
    audit_sales,
)



def test_sales_audit_detects_duplicate_ids():
    sales = pd.DataFrame({
        "id": ["A", "A"],
        "item_id": ["ITEM1", "ITEM1"],
        "dept_id": ["FOODS", "FOODS"],
        "cat_id": ["FOODS", "FOODS"],
        "store_id": ["CA_1", "CA_1"],
        "state_id": ["CA", "CA"],
        "d_1": [5, 3],
        "d_2": [0, 2],
    })

    result = audit_sales(sales)

    assert result["rows"] == 2
    assert result["daily_columns"] == 2
    assert result["duplicate_ids"] == 1
    assert result["zero_sales_cells"] == 1
    assert result["total_sales"] == 10


def test_calendar_audit_detects_duplicate_days():
    calendar = pd.DataFrame({
        "d": ["d_1", "d_1"],
        "date": ["2011-01-29", "2011-01-30"],
        "wm_yr_wk": [11101, 11101],
    })

    result = audit_calendar(calendar)

    assert result["rows"] == 2
    assert result["duplicate_day_ids"] == 1


def test_price_audit_detects_duplicate_keys():
    prices = pd.DataFrame({
        "store_id": ["CA_1", "CA_1"],
        "item_id": ["ITEM1", "ITEM1"],
        "wm_yr_wk": [11101, 11101],
        "sell_price": [2.5, 2.5],
    })

    result = audit_prices(prices)

    assert result["duplicate_keys"] == 1
    assert result["negative_prices"] == 0


def test_relationship_audit_detects_missing_prices():
    sales = pd.DataFrame({
        "item_id": ["ITEM1"],
        "store_id": ["CA_1"],
        "d_1": [5],
    })

    calendar = pd.DataFrame({
        "d": ["d_1"],
    })

    prices = pd.DataFrame({
        "item_id": ["ITEM2"],
        "store_id": ["CA_1"],
    })

    result = audit_relationships(
        sales,
        calendar,
        prices,
    )

    assert result["sales_days_missing_from_calendar"] == 0
    assert result["sales_item_store_pairs_without_prices"] == 1

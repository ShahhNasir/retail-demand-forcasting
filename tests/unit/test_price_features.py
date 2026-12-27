
import pandas as pd
import pytest

from retail_forecasting.features.price_features import (
    build_price_features,
)


def test_build_price_features_without_leakage():
    weekly_sales = pd.DataFrame(
        {
            "item_id": ["ITEM_1"],
            "store_id": ["STORE_1"],
            "week_100": [10],
            "week_101": [11],
            "week_102": [12],
            "week_103": [13],
            "week_104": [14],
            "week_105": [15],
            "week_106": [16],
            "week_107": [17],
            "week_108": [18],
            "week_109": [19],
        }
    )

    sell_prices = pd.DataFrame(
        {
            "item_id": ["ITEM_1", "ITEM_1"],
            "store_id": ["STORE_1", "STORE_1"],
            "wm_yr_wk": [100, 104],
            "sell_price": [10.0, 12.0],
        }
    )

    # Target position 8:
    # t-4 = week_104, t-8 = week_100.
    result = build_price_features(
        sell_prices,
        weekly_sales,
        target_positions=[8],
    )

    row = result.iloc[0]

    assert row["target_week"] == "week_108"
    assert row["cutoff_week"] == 104
    assert row["price_lag_4w"] == 12.0
    assert row["price_lag_8w"] == 10.0
    assert row["price_available_at_cutoff"] == 1
    assert row["price_available_8w"] == 1
    assert row["price_change_pct"] == pytest.approx(20.0)


def test_missing_price_remains_missing():
    weekly_sales = pd.DataFrame(
        {
            "item_id": ["ITEM_1"],
            "store_id": ["STORE_1"],
            **{f"week_{100 + i}": [10] for i in range(9)},
        }
    )

    sell_prices = pd.DataFrame(
        {
            "item_id": ["ITEM_1"],
            "store_id": ["STORE_1"],
            "wm_yr_wk": [100],
            "sell_price": [10.0],
        }
    )

    result = build_price_features(
        sell_prices,
        weekly_sales,
        target_positions=[8],
    )

    row = result.iloc[0]

    assert pd.isna(row["price_lag_4w"])
    assert row["price_available_at_cutoff"] == 0
    assert row["price_available_8w"] == 1
    assert row["price_lag_8w"] == 10.0
    assert pd.isna(row["price_change_pct"])


def test_duplicate_price_records_are_rejected():
    weekly_sales = pd.DataFrame(
        {
            "item_id": ["ITEM_1"],
            "store_id": ["STORE_1"],
            **{f"week_{100 + i}": [10] for i in range(9)},
        }
    )

    sell_prices = pd.DataFrame(
        {
            "item_id": ["ITEM_1", "ITEM_1"],
            "store_id": ["STORE_1", "STORE_1"],
            "wm_yr_wk": [100, 100],
            "sell_price": [10.0, 10.0],
        }
    )

    with pytest.raises(ValueError, match="Duplicate"):
        build_price_features(
            sell_prices,
            weekly_sales,
            target_positions=[8],
        )


import pandas as pd

from retail_forecasting.features.lag_features import (
    build_lag_features,
)


def test_lag_features_respect_four_week_information_delay():

    sales = {
        "id": ["ITEM1_CA1"],
        "item_id": ["ITEM1"],
        "dept_id": ["FOODS_1"],
        "cat_id": ["FOODS"],
        "store_id": ["CA1"],
        "state_id": ["CA"],
    }

    for position in range(20):
        sales[f"week_{position}"] = [float(position + 1)]

    weekly = pd.DataFrame(sales)

    result = build_lag_features(
        weekly_sales=weekly,
        target_positions=[15],
    )

    row = result.iloc[0]

    # Target position 15 has actual sales of 16.
    assert row["target_sales"] == 16

    # Four-week information delay:
    assert row["lag_4"] == 12

    assert row["lag_5"] == 11

    assert row["lag_8"] == 8

    assert row["lag_13"] == 3

    # Permitted four-week window:
    # positions 8, 9, 10, 11, 12? No:
    # For target position 15, the correct window is
    # positions 8? Let's calculate: 15-7 through 15-4.
    # Therefore: positions 8 through 11.
    assert row["rolling_mean_4"] == 10.5

    assert row["rolling_max_4"] == 12.0


def test_invalid_target_position_is_rejected():

    weekly = pd.DataFrame({
        "id": ["ITEM1"],
        "item_id": ["ITEM1"],
        "dept_id": ["FOODS_1"],
        "cat_id": ["FOODS"],
        "store_id": ["CA1"],
        "state_id": ["CA"],
        **{
            f"week_{i}": [float(i)]
            for i in range(20)
        },
    })

    try:
        build_lag_features(
            weekly_sales=weekly,
            target_positions=[5],
        )
    except ValueError as exc:
        assert "Target positions must be at least" in str(exc)
    else:
        raise AssertionError("Expected ValueError was not raised.")

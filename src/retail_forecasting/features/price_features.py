
from __future__ import annotations

import pandas as pd

IDENTIFIER_COLUMNS = ["item_id", "store_id"]
REQUIRED_PRICE_COLUMNS = ["item_id", "store_id", "wm_yr_wk", "sell_price"]


def build_price_features(
    sell_prices: pd.DataFrame,
    weekly_sales: pd.DataFrame,
    target_positions: list[int],
) -> pd.DataFrame:
    """
    Build price features using only prices from target week t-4
    and earlier.

    price_lag_4w: price recorded at t-4.
    price_lag_8w: price recorded at t-8.

    Missing exact-week price observations remain missing.
    """

    missing = set(REQUIRED_PRICE_COLUMNS) - set(sell_prices.columns)

    if missing:
        raise ValueError(
            f"Price data is missing required columns: {sorted(missing)}"
        )

    if not set(IDENTIFIER_COLUMNS).issubset(weekly_sales.columns):
        raise ValueError("Weekly sales is missing item/store identifiers.")

    if not target_positions:
        raise ValueError("At least one target position is required.")

    weekly_columns = [
        column
        for column in weekly_sales.columns
        if column.startswith("week_")
    ]

    if not weekly_columns:
        raise ValueError("No weekly sales columns were found.")

    if len(set(target_positions)) != len(target_positions):
        raise ValueError("Target positions must be unique.")

    for position in target_positions:
        if not isinstance(position, int) or isinstance(position, bool):
            raise ValueError("Target positions must be integers.")

        if position < 8 or position >= len(weekly_columns):
            raise ValueError(
                f"Target position {position} must be between 8 "
                f"and {len(weekly_columns) - 1}."
            )

    prices = sell_prices[REQUIRED_PRICE_COLUMNS].copy()

    prices["wm_yr_wk"] = pd.to_numeric(
        prices["wm_yr_wk"], errors="raise"
    ).astype("int64")

    prices["sell_price"] = pd.to_numeric(
        prices["sell_price"], errors="raise"
    )

    if prices["sell_price"].isna().any():
        raise ValueError("Sell prices cannot contain missing values.")

    if (prices["sell_price"] <= 0).any():
        raise ValueError("Sell prices must be positive.")

    price_keys = ["item_id", "store_id", "wm_yr_wk"]

    if prices.duplicated(price_keys).any():
        raise ValueError("Duplicate item/store/week price records found.")

    price_lookup = prices.rename(
        columns={"sell_price": "price_lag_4w"}
    )

    price_lookup_8w = prices.rename(
        columns={"sell_price": "price_lag_8w"}
    )

    identifier_data = weekly_sales[
        IDENTIFIER_COLUMNS
    ].reset_index(drop=True)

    feature_frames = []

    for position in target_positions:
        cutoff_week = int(weekly_columns[position - 4].removeprefix("week_"))
        older_week = int(weekly_columns[position - 8].removeprefix("week_"))

        frame = identifier_data.copy()

        frame["target_position"] = position
        frame["target_week"] = weekly_columns[position]
        frame["cutoff_week"] = cutoff_week
        frame["older_price_week"] = older_week

        frame = frame.merge(
            price_lookup[
                ["item_id", "store_id", "wm_yr_wk", "price_lag_4w"]
            ],
            left_on=["item_id", "store_id", "cutoff_week"],
            right_on=["item_id", "store_id", "wm_yr_wk"],
            how="left",
            validate="many_to_one",
        ).drop(columns="wm_yr_wk")

        frame = frame.merge(
            price_lookup_8w[
                ["item_id", "store_id", "wm_yr_wk", "price_lag_8w"]
            ],
            left_on=["item_id", "store_id", "older_price_week"],
            right_on=["item_id", "store_id", "wm_yr_wk"],
            how="left",
            validate="many_to_one",
        ).drop(columns="wm_yr_wk")

        frame["price_available_at_cutoff"] = (
            frame["price_lag_4w"].notna().astype("int8")
        )

        frame["price_available_8w"] = (
            frame["price_lag_8w"].notna().astype("int8")
        )

        frame["price_change_pct"] = (
            frame["price_lag_4w"] / frame["price_lag_8w"] - 1
        ) * 100

        feature_frames.append(frame)

    return pd.concat(feature_frames, ignore_index=True)

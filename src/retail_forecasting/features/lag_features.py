
from __future__ import annotations

import numpy as np
import pandas as pd

IDENTIFIER_COLUMNS = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
]

MIN_HISTORY = 13
INFORMATION_DELAY = 4


def build_lag_features(
    weekly_sales: pd.DataFrame,
    target_positions: list[int],
) -> pd.DataFrame:
    """
    Build leakage-safe weekly demand features.

    target_positions are zero-based positions in the weekly
    sales columns, not the original M5 week identifiers.

    The latest historical observation used for target position t
    is t - 4.
    """

    if not target_positions:
        raise ValueError("At least one target position is required.")

    weekly_columns = [
        column for column in weekly_sales.columns
        if column.startswith("week_")
    ]

    missing_identifiers = (
        set(IDENTIFIER_COLUMNS) - set(weekly_sales.columns)
    )

    if missing_identifiers:
        raise ValueError(
            f"Missing identifier columns: {missing_identifiers}"
        )

    if not weekly_columns:
        raise ValueError("No weekly sales columns found.")

    positions = np.asarray(target_positions, dtype=np.int32)

    if np.any(positions < MIN_HISTORY):
        raise ValueError(
            f"Target positions must be at least {MIN_HISTORY}."
        )

    if np.any(positions >= len(weekly_columns)):
        raise ValueError("Target position exceeds available weeks.")

    if len(np.unique(positions)) != len(positions):
        raise ValueError("Duplicate target positions found.")

    # Convert weekly observations into a compact numerical matrix.
    sales_matrix = weekly_sales[weekly_columns].to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(sales_matrix).all():
        raise ValueError("Sales matrix contains non-finite values.")

    if np.any(sales_matrix < 0):
        raise ValueError("Negative sales values detected.")

    # Historical demand at different offsets.
    lag_4 = sales_matrix[:, positions - 4]
    lag_5 = sales_matrix[:, positions - 5]
    lag_8 = sales_matrix[:, positions - 8]
    lag_13 = sales_matrix[:, positions - 13]

    # Four most recent permitted observations:
    # t-4, t-5, t-6, t-7.
    rolling_4 = np.stack(
        [
            sales_matrix[:, positions - offset]
            for offset in range(4, 8)
        ],
        axis=-1,
    )

    # Eight most recent permitted observations:
    # t-4 through t-11.
    rolling_8 = np.stack(
        [
            sales_matrix[:, positions - offset]
            for offset in range(4, 12)
        ],
        axis=-1,
    )

    metadata = weekly_sales[
        IDENTIFIER_COLUMNS
    ].reset_index(drop=True)

    n_series = len(weekly_sales)
    n_targets = len(positions)

    # Repeat identifiers for every requested prediction week.
    result = pd.DataFrame({
        "id": np.repeat(
            metadata["id"].to_numpy(),
            n_targets,
        ),
        "item_id": np.repeat(
            metadata["item_id"].to_numpy(),
            n_targets,
        ),
        "dept_id": np.repeat(
            metadata["dept_id"].to_numpy(),
            n_targets,
        ),
        "cat_id": np.repeat(
            metadata["cat_id"].to_numpy(),
            n_targets,
        ),
        "store_id": np.repeat(
            metadata["store_id"].to_numpy(),
            n_targets,
        ),
        "state_id": np.repeat(
            metadata["state_id"].to_numpy(),
            n_targets,
        ),
        "target_position": np.tile(
            positions,
            n_series,
        ),
        "target_week": np.tile(
            np.asarray(weekly_columns)[positions],
            n_series,
        ),
        "lag_4": lag_4.reshape(-1),
        "lag_5": lag_5.reshape(-1),
        "lag_8": lag_8.reshape(-1),
        "lag_13": lag_13.reshape(-1),
        "rolling_mean_4": rolling_4.mean(
            axis=-1
        ).reshape(-1),
        "rolling_std_4": rolling_4.std(
            axis=-1,
            ddof=1,
        ).reshape(-1),
        "rolling_max_4": rolling_4.max(
            axis=-1
        ).reshape(-1),
        "rolling_mean_8": rolling_8.mean(
            axis=-1
        ).reshape(-1),
        "target_sales": sales_matrix[
            :,
            positions,
        ].reshape(-1),
    })

    return result

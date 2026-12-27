
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "model_dataset_v2"
MANIFEST_PATH = DATA_DIR / "manifest.csv"
WEEKLY_PATH = ROOT / "data" / "processed" / "weekly_sales.parquet"

NEW_FEATURES = [
    "recent_nonzero_rate",
    "recent_mean_positive_demand",
    "weeks_since_last_sale",
    "recent_mean_demand",
    "demand_history_weeks",
]

BASE_COLUMNS = 38
EXPECTED_COLUMNS = BASE_COLUMNS + len(NEW_FEATURES)


def verify_feature_values(frame, weekly_index, weekly_columns, position):
    cutoff = position - 4
    start = max(0, cutoff - 12)

    history_columns = weekly_columns[start : cutoff + 1]

    history = weekly_index.loc[
        frame["id"].to_numpy(),
        history_columns,
    ].to_numpy(dtype=np.float64)

    positive = history > 0
    count = positive.sum(axis=1)
    history_length = history.shape[1]

    expected_rate = count / history_length

    positive_sum = np.where(positive, history, 0).sum(axis=1)

    expected_positive_mean = np.divide(
        positive_sum,
        count,
        out=np.full(len(frame), np.nan),
        where=count > 0,
    )

    expected_mean = history.mean(axis=1)

    reversed_positive = positive[:, ::-1]
    has_sale = reversed_positive.any(axis=1)

    expected_last_sale = np.where(
        has_sale,
        np.argmax(reversed_positive, axis=1),
        history_length + 1,
    )

    expected_history_length = np.full(
        len(frame),
        history_length,
    )

    comparisons = {
        "recent_nonzero_rate": expected_rate,
        "recent_mean_positive_demand": expected_positive_mean,
        "weeks_since_last_sale": expected_last_sale,
        "recent_mean_demand": expected_mean,
        "demand_history_weeks": expected_history_length,
    }

    for column, expected in comparisons.items():
        actual = frame[column].to_numpy(dtype=np.float64)

        if not np.allclose(
            actual,
            expected,
            rtol=1e-5,
            atol=1e-5,
            equal_nan=True,
        ):
            raise ValueError(
                f"Feature mismatch: {column}, "
                f"target position {position}"
            )


def main():
    manifest = pd.read_csv(MANIFEST_PATH)
    weekly_sales = pd.read_parquet(WEEKLY_PATH)

    weekly_columns = [
        column
        for column in weekly_sales.columns
        if column.startswith("week_")
    ]

    weekly_index = weekly_sales.set_index("id")

    if len(manifest) != 260:
        raise ValueError(f"Expected 260 files, found {len(manifest)}")

    expected_positions = (
        set(range(13, 265))
        | set(range(265, 273))
    )

    actual_positions = set(
        manifest["target_position"].astype(int)
    )

    if actual_positions != expected_positions:
        raise ValueError("Manifest target positions are incorrect.")

    checked_rows = 0

    for row in manifest.itertuples(index=False):
        path = ROOT / row.file

        if not path.exists():
            raise FileNotFoundError(path)

        frame = pd.read_parquet(path)

        if len(frame) != 30490:
            raise ValueError(f"Unexpected row count: {path}")

        if len(frame.columns) != EXPECTED_COLUMNS:
            raise ValueError(
                f"Expected {EXPECTED_COLUMNS} columns, "
                f"found {len(frame.columns)}: {path}"
            )

        missing = set(NEW_FEATURES) - set(frame.columns)

        if missing:
            raise ValueError(f"Missing features: {missing}")

        if frame["id"].duplicated().any():
            raise ValueError(f"Duplicate IDs: {path}")

        rate = frame["recent_nonzero_rate"]
        if rate.isna().any() or not rate.between(0, 1).all():
            raise ValueError(f"Invalid nonzero rate: {path}")

        if frame["recent_mean_demand"].isna().any():
            raise ValueError(f"Missing recent mean: {path}")

        if (frame["recent_mean_demand"] < 0).any():
            raise ValueError(f"Negative recent mean: {path}")

        if (
            frame["recent_mean_positive_demand"].dropna() < 0
        ).any():
            raise ValueError(f"Negative positive-demand mean: {path}")

        if (
            frame["weeks_since_last_sale"].isna().any()
            or (frame["weeks_since_last_sale"] < 0).any()
        ):
            raise ValueError(f"Invalid last-sale age: {path}")

        position = int(row.target_position)
        cutoff = position - 4
        history_length = min(cutoff + 1, 13)

        if not (
            frame["demand_history_weeks"] == history_length
        ).all():
            raise ValueError(f"Incorrect history length: {path}")

        if (
            frame["weeks_since_last_sale"] > history_length + 1
        ).any():
            raise ValueError(f"Invalid last-sale sentinel: {path}")

        verify_feature_values(
            frame,
            weekly_index,
            weekly_columns,
            position,
        )

        checked_rows += len(frame)

    print("\nINTERMITTENCY FEATURE VALIDATION")
    print("-" * 60)
    print("Files validated:", len(manifest))
    print("Rows validated:", checked_rows)
    print("New features:", len(NEW_FEATURES))
    print("Independent feature recalculation: PASSED")
    print("Four-week cutoff checks: PASSED")
    print("\nALL INTERMITTENCY FEATURE CHECKS PASSED.")


if __name__ == "__main__":
    main()

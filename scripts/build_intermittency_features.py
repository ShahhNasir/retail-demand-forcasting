
from pathlib import Path
import shutil

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

SOURCE_DIR = ROOT / "data" / "processed" / "model_dataset"
OUTPUT_DIR = ROOT / "data" / "processed" / "model_dataset_v2"

MANIFEST_PATH = SOURCE_DIR / "manifest.csv"
WEEKLY_PATH = ROOT / "data" / "processed" / "weekly_sales.parquet"

HISTORY_WINDOW = 13
INFORMATION_DELAY = 4


def build_demand_features(
    weekly_index,
    identifiers,
    target_position,
    weekly_columns,
):
    cutoff_position = target_position - INFORMATION_DELAY

    start_position = max(
        0,
        cutoff_position - HISTORY_WINDOW + 1,
    )

    history_columns = weekly_columns[
        start_position : cutoff_position + 1
    ]

    history = weekly_index.loc[
        identifiers,
        history_columns,
    ].to_numpy(dtype=np.float32)

    positive = history > 0

    history_count = len(history_columns)
    positive_count = positive.sum(axis=1)

    positive_sum = np.where(positive, history, 0).sum(axis=1)

    mean_demand = history.mean(axis=1)

    mean_positive = np.divide(
        positive_sum,
        positive_count,
        out=np.full(len(identifiers), np.nan, dtype=np.float32),
        where=positive_count > 0,
    )

    nonzero_rate = positive_count / history_count

    reversed_positive = positive[:, ::-1]

    has_sale = reversed_positive.any(axis=1)

    last_sale_age = np.where(
        has_sale,
        np.argmax(reversed_positive, axis=1),
        history_count + 1,
    )

    return pd.DataFrame(
        {
            "recent_nonzero_rate": nonzero_rate.astype(np.float32),
            "recent_mean_positive_demand": mean_positive,
            "weeks_since_last_sale": last_sale_age.astype(np.float32),
            "recent_mean_demand": mean_demand.astype(np.float32),
            "demand_history_weeks": np.full(
                len(identifiers),
                history_count,
                dtype=np.int8,
            ),
        }
    )


def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}\n"
            "Do not overwrite an existing experiment."
        )

    manifest = pd.read_csv(MANIFEST_PATH)
    weekly_sales = pd.read_parquet(WEEKLY_PATH)

    weekly_columns = [
        column
        for column in weekly_sales.columns
        if column.startswith("week_")
    ]

    weekly_index = weekly_sales.set_index("id")

    if not weekly_index.index.is_unique:
        raise ValueError("Weekly sales IDs are not unique.")

    OUTPUT_DIR.mkdir(parents=True)

    updated_manifest = manifest.copy()
    updated_paths = []

    for row in manifest.itertuples(index=False):
        source_path = ROOT / row.file

        frame = pd.read_parquet(source_path)

        position = int(row.target_position)

        features = build_demand_features(
            weekly_index=weekly_index,
            identifiers=frame["id"].to_numpy(),
            target_position=position,
            weekly_columns=weekly_columns,
        )

        if len(features) != len(frame):
            raise ValueError("Feature row count mismatch.")

        if features.isna().all().all():
            raise ValueError("All engineered features are missing.")

        output_split = OUTPUT_DIR / row.split
        output_split.mkdir(parents=True, exist_ok=True)

        output_path = output_split / source_path.name

        augmented = pd.concat(
            [
                frame.reset_index(drop=True),
                features.reset_index(drop=True),
            ],
            axis=1,
        )

        if augmented.columns.duplicated().any():
            raise ValueError("Duplicate columns after feature merge.")

        augmented.to_parquet(
            output_path,
            index=False,
            compression="snappy",
        )

        updated_paths.append(
            str(output_path.relative_to(ROOT))
        )

    updated_manifest["file"] = updated_paths

    updated_manifest.to_csv(
        OUTPUT_DIR / "manifest.csv",
        index=False,
    )

    print("\nINTERMITTENCY FEATURE BUILD COMPLETE")
    print("-" * 60)
    print("Files created:", len(updated_manifest))
    print("Training weeks:", (updated_manifest["split"] == "train").sum())
    print(
        "Validation weeks:",
        (updated_manifest["split"] == "validation").sum(),
    )
    print("New features:")
    print(
        "recent_nonzero_rate, recent_mean_positive_demand, "
        "weeks_since_last_sale, recent_mean_demand, "
        "demand_history_weeks"
    )
    print("Output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

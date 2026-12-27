
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "model_dataset_v2"
MANIFEST_PATH = DATA_DIR / "manifest.csv"

ARTIFACTS_DIR = ROOT / "artifacts"
OUTPUT_PATH = ARTIFACTS_DIR / "category_vocabularies.json"

CATEGORICAL_FEATURES = [
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
]

FIT_POSITIONS = list(range(13, 261))


def main():
    manifest = pd.read_csv(MANIFEST_PATH)

    selected = (
        manifest[
            manifest["target_position"].isin(FIT_POSITIONS)
        ]
        .sort_values("target_position")
    )

    if len(selected) != len(FIT_POSITIONS):
        raise ValueError(
            f"Expected {len(FIT_POSITIONS)} training files, "
            f"found {len(selected)}."
        )

    category_levels = {
        column: []
        for column in CATEGORICAL_FEATURES
    }

    seen = {
        column: set()
        for column in CATEGORICAL_FEATURES
    }

    for index, row in enumerate(selected.itertuples(index=False), 1):
        file_path = ROOT / row.file

        frame = pd.read_parquet(
            file_path,
            columns=CATEGORICAL_FEATURES,
        )

        for column in CATEGORICAL_FEATURES:
            for value in frame[column].dropna().unique():
                value = str(value)

                if value not in seen[column]:
                    seen[column].add(value)
                    category_levels[column].append(value)

        if index % 25 == 0 or index == len(selected):
            print(
                f"Processed training files: {index}/{len(selected)}"
            )

    result = {
        "model_version": "3.0",
        "training_positions": {
            "start": 13,
            "end": 260,
            "count": len(FIT_POSITIONS),
        },
        "categorical_features": category_levels,
        "category_counts": {
            column: len(values)
            for column, values in category_levels.items()
        },
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\nCATEGORY VOCABULARY EXPORT COMPLETE")

    for column, count in result["category_counts"].items():
        print(f"{column}: {count} categories")

    print(f"\nSaved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

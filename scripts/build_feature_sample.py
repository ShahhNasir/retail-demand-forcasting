
from pathlib import Path

import pandas as pd

from retail_forecasting.features.lag_features import (
    build_lag_features,
)

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "processed" / "weekly_sales.parquet"

OUTPUT = ROOT / "data" / "processed" / "feature_sample.parquet"


def main() -> None:
    print("Loading weekly sales dataset...")

    weekly_sales = pd.read_parquet(INPUT)

    print("Building sample features...")

    features = build_lag_features(
        weekly_sales=weekly_sales,
        target_positions=[20, 21, 22],
    )

    print("\nFeature dataset shape:", features.shape)

    print("\nFeature columns:")
    print(features.columns.tolist())

    print("\nSample records:")
    print(features.head(10).to_string(index=False))

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    features.to_parquet(
        OUTPUT,
        index=False,
    )

    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()

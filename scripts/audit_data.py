
import json
from pathlib import Path

import pandas as pd

from retail_forecasting.data.quality import (
    audit_calendar,
    audit_prices,
    audit_relationships,
    audit_sales,
)


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"


def main() -> None:
    print("Loading M5 datasets...")

    sales = pd.read_csv(
        RAW / "sales_train_validation.csv"
    )

    calendar = pd.read_csv(
        RAW / "calendar.csv"
    )

    prices = pd.read_csv(
        RAW / "sell_prices.csv"
    )

    print("Running data quality audits...")

    report = {
        "sales": audit_sales(sales),
        "calendar": audit_calendar(calendar),
        "prices": audit_prices(prices),
        "relationships": audit_relationships(
            sales,
            calendar,
            prices,
        ),
    }

    REPORTS.mkdir(parents=True, exist_ok=True)

    output_path = REPORTS / "data_quality_report.json"

    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n========== DATA QUALITY REPORT ==========")

    print(json.dumps(report, indent=4))

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()

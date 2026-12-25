
# Data Quality Assessment

## Dataset

M5 Forecasting Accuracy — Walmart retail sales.

## Source tables

1. sales_train_validation.csv
2. calendar.csv
3. sell_prices.csv

## Validation dimensions

### Sales
- Required identifiers
- Product-store uniqueness
- Missing values
- Negative sales
- Zero-sales distribution

### Calendar
- Day identifier uniqueness
- Date validity
- Date continuity
- Week identifier availability

### Prices
- Composite-key uniqueness
- Missing values
- Zero and negative prices
- Product and store coverage

### Cross-table relationships
- Sales-to-calendar day mapping
- Sales-to-price product-store mapping
- Weekly price coverage

## Results

See `reports/data_quality_report.json`.

## Interpretation

Missing values and zero-sales observations will be
interpreted according to their business meaning.

No records will be deleted or imputed without a
documented justification.

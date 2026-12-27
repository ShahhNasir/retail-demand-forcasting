# Retail Demand Forecasting — Model Evaluation

## 1. Evaluation Objective

The objective is to evaluate weekly retail demand forecasts at the product-store level.

The evaluation compares:

- A last-available-week baseline.
- A seasonal-naive baseline.
- XGBoost version 2.
- XGBoost version 3 with additional intermittency features.

The primary metric is Weighted Absolute Percentage Error (WAPE).

## 2. Dataset and Evaluation Setup

The project uses the M5 Walmart Sales dataset.

The dataset contains 30,490 product-store combinations.

Daily sales are aggregated into calendar-aligned weekly demand. Incomplete target weeks are excluded.

A four-week information delay is applied to historical features.

### Temporal Partition

| Partition | Target weeks | Number of weeks |
|---|---|---:|
| Model fitting | Positions 13–260 | 248 |
| Early stopping | Positions 261–264 | 4 |
| Final evaluation | Positions 265–272 | 8 |

The model uses earlier historical observations to predict later weeks.

**Evaluation qualification:** This is a retrospective rolling-origin temporal holdout. The final eight-week period had been inspected during earlier validation experiments, so it should not be described as an untouched, never-inspected test set.

As the evaluation rolls forward, historical observations become available once they satisfy the four-week information delay.

## 3. Evaluation Metrics

### Weighted Absolute Percentage Error (WAPE)

WAPE measures aggregate absolute forecasting error relative to aggregate actual demand.

\[
WAPE = \frac{\sum |y_i-\hat{y}_i|}{\sum |y_i|}\times100
\]

Where:

- \(y_i\) is actual demand.
- \(\hat{y}_i\) is predicted demand.

Lower WAPE indicates better aggregate forecast accuracy.

WAPE is calculated across all evaluated product-store observations, rather than averaging individual percentage errors.

### Mean Absolute Error (MAE)

\[
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]

MAE measures the average absolute prediction error in sales units.

## 4. Baseline Results

Two baseline forecasting approaches were evaluated.

| Model | WAPE |
|---|---:|
| Last available week (lag 4) | 46.798797% |
| Seasonal naive (52-week lag) | 64.185346% |

The last-available-week baseline performed better than the seasonal-naive baseline on this evaluation period.

The last-available-week baseline is the primary comparison for the XGBoost models.

## 5. XGBoost Model Results

### Version 2

The initial XGBoost model uses 28 features.

| Metric | Result |
|---|---:|
| WAPE | 41.371231% |
| MAE | 4.002348 |
| Best iteration | 157 |
| Feature count | 28 |

### Version 3

Version 3 introduces five additional intermittency-related features.

| Metric | Result |
|---|---:|
| WAPE | 41.085585% |
| MAE | 3.974714 |
| Best iteration | 153 |
| Feature count | 33 |

### Champion Comparison

| Model | WAPE |
|---|---:|
| Last available week | 46.798797% |
| XGBoost v2 | 41.371231% |
| XGBoost v3 | 41.085585% |

Version 3 reduced WAPE by approximately 0.286 percentage points compared with version 2.

Compared with the last-available-week baseline, version 3 reduced WAPE by approximately 5.713 percentage points.

The improvement from version 2 to version 3 is modest and should not be interpreted as statistically established.

## 6. Intermittency Feature Experiment

Five features were introduced to represent intermittent demand patterns:

- `recent_nonzero_rate`
- `recent_mean_positive_demand`
- `weeks_since_last_sale`
- `recent_mean_demand`
- `demand_history_weeks`

These features are calculated using historical sales available at the four-week cutoff.

The expanded dataset was independently validated for feature correctness and information-cutoff compliance.

Version 3 improved aggregate WAPE and MAE relative to version 2.

It also reduced prediction error on zero-actual-demand observations.

However, positive-demand underforecasting became somewhat stronger. The improvement was not uniform across every department.

The experiment therefore represents a modest improvement, not a complete solution to intermittent demand forecasting.

## 7. Error Analysis Findings

The error analysis identified several important patterns.

### Department-Level Performance

| Department | XGBoost v2 WAPE |
|---|---:|
| HOBBIES_2 | 84.96% |
| HOUSEHOLD_2 | 58.66% |
| FOODS_1 | 48.03% |
| HOBBIES_1 | 46.84% |
| FOODS_2 | 39.88% |
| FOODS_3 | 38.97% |
| HOUSEHOLD_1 | 36.97% |

HOBBIES_2 was the most challenging department in the version 2 analysis.

### Zero-Demand Observations

In the final evaluation period:

- 44,236 observations had zero actual demand.
- This represented approximately 18.14% of evaluated observations.
- Version 2 had an average prediction of approximately 3.253 units when actual demand was zero.
- Version 3 reduced this average to approximately 3.203 units.

This highlights the challenge of forecasting intermittent demand at product-store level.

## 8. Model Selection Decision

XGBoost v3 was retained as the provisional champion because it achieved:

- Lower aggregate WAPE than version 2.
- Lower MAE than version 2.
- Improvements across most evaluated departments.
- A reduction in average predicted demand on zero-actual observations.

The improvement is relatively small, and the eight-week evaluation period limits the strength of statistical conclusions.

The model should therefore be described as a provisional champion rather than a universally optimal forecasting solution.

## 9. Limitations

Current evaluation limitations include:

1. Only eight final evaluation weeks are used.
2. The evaluation period was inspected during earlier experiments.
3. Results may vary across seasonal periods.
4. Aggregate WAPE can conceal poor performance in low-volume segments.
5. Intermittent demand remains difficult to forecast.
6. The experiment does not establish statistical significance for the v2-to-v3 improvement.

## 10. Future Evaluation Improvements

Potential improvements include:

- Evaluating across multiple seasonal windows.
- Repeating rolling-origin backtests.
- Comparing performance by product, store and department.
- Tracking forecast bias alongside WAPE and MAE.
- Evaluating zero-demand false-positive behavior.
- Establishing a genuinely untouched future evaluation period.
- Monitoring model performance after deployment.

## 11. Final Conclusion

XGBoost v3 is the current provisional champion for this project.

It improves upon the last-available-week baseline and provides a modest improvement over XGBoost v2 through additional demand-intermittency features.

The evaluation demonstrates a practical forecasting pipeline while making its temporal evaluation constraints and remaining weaknesses explicit.
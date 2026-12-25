
# Feature Engineering

## Objective

Generate historical demand features for weekly retail forecasting.

## Information availability policy

The latest permitted sales observation for target week t
is t-4.

## Lag features

- lag_4
- lag_5
- lag_8
- lag_13

## Rolling features

- rolling_mean_4
- rolling_std_4
- rolling_max_4
- rolling_mean_8

## Leakage prevention

Rolling windows use only observations available
through target_position - 4.

Target sales are stored separately from input features.

## Implementation

Feature generation uses NumPy vectorized operations
to reduce Python-level iteration.

## Validation

Unit tests verify:

- Correct lag calculations.
- Correct rolling calculations.
- Four-week information delay.
- Invalid target positions are rejected.

## Future additions

- Calendar features.
- Event indicators.
- Price features.
- Chronological backtesting.



from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    """Input schema for a retail demand prediction request."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(min_length=1)
    dept_id: str = Field(min_length=1)
    cat_id: str = Field(min_length=1)
    store_id: str = Field(min_length=1)
    state_id: str = Field(min_length=1)

    lag_4: float = Field(ge=0)
    lag_5: float = Field(ge=0)
    lag_8: float = Field(ge=0)
    lag_13: float = Field(ge=0)

    rolling_mean_4: float = Field(ge=0)
    rolling_std_4: float = Field(ge=0)
    rolling_max_4: float = Field(ge=0)
    rolling_mean_8: float = Field(ge=0)

    event_days: int = Field(ge=0)
    event_count: int = Field(ge=0)

    snap_days_CA: int = Field(ge=0)
    snap_days_TX: int = Field(ge=0)
    snap_days_WI: int = Field(ge=0)

    month: int = Field(ge=1, le=12)
    quarter: int = Field(ge=1, le=4)
    year: int = Field(ge=2011, le=2030)
    iso_week: int = Field(ge=1, le=53)
    has_event: int = Field(ge=0, le=1)

    price_lag_4w: float | None = Field(default=None, ge=0)
    price_lag_8w: float | None = Field(default=None, ge=0)

    price_available_at_cutoff: int = Field(ge=0, le=1)
    price_available_8w: int = Field(ge=0, le=1)
    price_change_pct: float | None = None

    recent_nonzero_rate: float = Field(ge=0, le=1)
    recent_mean_positive_demand: float | None = Field(default=None, ge=0)
    weeks_since_last_sale: int = Field(ge=0)
    recent_mean_demand: float = Field(ge=0)
    demand_history_weeks: int = Field(ge=0)

    id: str | None = None
    target_week: str | None = None


class PredictionResponse(BaseModel):
    """Output schema for a retail demand forecast."""

    item_id: str
    store_id: str
    target_week: str | None = None
    predicted_demand: float
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    feature_count: int
    prediction_target: str
    evaluation_metric: str
    evaluation_wape_percent: float
    evaluation_mae: float

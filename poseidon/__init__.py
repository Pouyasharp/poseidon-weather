"""
poseidon-weather: a small library for joining ad-performance data with
Open-Meteo historical weather, then correlating/lagging/regressing the two.

The library is designed to be importable. See `examples/01_basic_pipeline.py`
for end-to-end usage on a synthetic dataset, and `docs/METHODOLOGY.md` for the
analytical rationale behind each module.

Public API
----------
- `weather.fetch_historical(lat, lon, start, end, ...)` -> list of daily records
- `join.panel_with_weather(ads_df, weather_df)` -> merged DataFrame
- `correlate.weather_perf_correlations(panel, ...)` -> DataFrame of Pearson r
- `lag.lag_correlations(panel, lags, ...)` -> DataFrame of lagged correlations
- `regression.ols_weather(panel, target, predictors, ...)` -> fitted summary
- `viz.*` -> plotting helpers (heatmap, time series, scatter)
"""
from . import weather, join, correlate, lag, regression, viz

__version__ = "0.1.0"
__all__ = ["weather", "join", "correlate", "lag", "regression", "viz"]

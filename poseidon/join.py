"""
join.py — load an ad-performance panel and merge it with weather data.

The library assumes a "long" ad panel with at least these columns:
    date        (datetime / date)
    city_slug   (str)
    show        (str)   — the campaign / show / vertical identifier
    spend       (float) — ad spend (USD)
    purchases   (float) — purchases attributable to the ad day
    impressions (float) — impressions
    link_clicks (float) — link clicks
    reach       (float, optional)

The function `panel_with_weather` is the canonical entry point: it
takes a pre-loaded ad DataFrame and a weather DataFrame (one row per
city per day) and returns the joined long-form panel.
"""
from __future__ import annotations
from typing import Iterable
import pandas as pd
import numpy as np

from .weather import add_severe_flag, add_daylight_hours


# Default weather columns the join keeps from the weather DataFrame.
# Open-Meteo returns many; we keep the ones with the strongest
# hypothesized effects on ad performance.
DEFAULT_WEATHER_COLS: list[str] = [
    "temperature_2m_mean", "temperature_2m_min", "temperature_2m_max",
    "precipitation_sum", "rain_sum", "snowfall_sum",
    "wind_speed_10m_max", "wind_gusts_10m_max",
    "sunshine_duration", "shortwave_radiation_sum", "cloud_cover_mean",
    "relative_humidity_2m_mean", "apparent_temperature_mean",
    "daylight_hours", "severe_flag",
]


def compute_roas(df: pd.DataFrame, spend_col: str = "spend", purchases_col: str = "purchases") -> pd.DataFrame:
    """
    Add a `roas` column = purchases / spend.  Returns 0 where spend is 0
    to avoid divide-by-zero; the column is still informative for filtering.
    """
    df = df.copy()
    df["roas"] = df[purchases_col] / df[spend_col].replace(0, np.nan)
    return df


def compute_ctr(df: pd.DataFrame, clicks_col: str = "link_clicks", impressions_col: str = "impressions") -> pd.DataFrame:
    """Add a `ctr_pct` column = clicks / impressions × 100.  Returns NaN where impressions = 0."""
    df = df.copy()
    df["ctr_pct"] = df[clicks_col] / df[impressions_col].replace(0, np.nan) * 100
    return df


def panel_with_weather(
    ads_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    weather_cols: Iterable[str] | None = None,
    add_features: bool = True,
) -> pd.DataFrame:
    """
    Join an ad panel with a weather panel on (date, city_slug).

    Parameters
    ----------
    ads_df : pd.DataFrame
        Ad panel (long form).  Must have `date`, `city_slug`, and at
        least one of (`spend`, `purchases`, `impressions`).
    weather_df : pd.DataFrame
        Weather panel.  Must have `date`, `city_slug`, and the
        requested weather columns.  Will be enriched with `daylight_hours`
        and `severe_flag` if not present and `add_features=True`.
    weather_cols : iterable of str, optional
        Which weather columns to keep in the join.  Defaults to
        `DEFAULT_WEATHER_COLS`.
    add_features : bool
        If True, derive `daylight_hours` (from sunrise/sunset) and
        `severe_flag` (from `weather_code`) on the weather frame
        before joining.

    Returns
    -------
    pd.DataFrame
        Long-form panel with ad metrics + weather columns + derived
        `roas` and `ctr_pct` columns.  One row per (date, city_slug, show).
    """
    weather_cols = list(weather_cols) if weather_cols is not None else list(DEFAULT_WEATHER_COLS)
    weather_df = weather_df.copy()

    if add_features:
        if "daylight_hours" not in weather_df.columns and {"sunrise", "sunset"}.issubset(weather_df.columns):
            weather_df = add_daylight_hours(weather_df)
        if "severe_flag" not in weather_df.columns and "weather_code" in weather_df.columns:
            weather_df = add_severe_flag(weather_df)

    keep_cols = ["date", "city_slug"] + [c for c in weather_cols if c in weather_df.columns]
    weather_slim = weather_df[keep_cols].drop_duplicates(["date", "city_slug"])

    # Normalize types so the merge is clean.
    ads_df = ads_df.copy()
    ads_df["date"] = pd.to_datetime(ads_df["date"])
    weather_slim["date"] = pd.to_datetime(weather_slim["date"])

    merged = ads_df.merge(weather_slim, on=["date", "city_slug"], how="left")
    merged = compute_roas(merged)
    if {"impressions", "link_clicks"}.issubset(merged.columns):
        merged = compute_ctr(merged)
    return merged


def daily_city_aggregate(
    panel: pd.DataFrame, by_show: bool = True
) -> pd.DataFrame:
    """
    Aggregate to one row per (date, city_slug) — or (date, city_slug, show)
    if `by_show=True` — summing spend and purchases, averaging weather vars.

    This is the right input shape for a "did today's weather move my
    spend-effective outcomes" question.
    """
    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])

    group_keys = ["date", "city_slug", "show"] if by_show else ["date", "city_slug"]
    num_cols = [c for c in panel.columns if c not in group_keys + ["in_preshow"]]

    # Sum the ad metrics, take the first weather value (same for all rows in group).
    agg: dict[str, str] = {}
    for c in num_cols:
        if c in {"spend", "purchases", "impressions", "link_clicks", "results", "reach", "landing_page_views"}:
            agg[c] = "sum"
        else:
            agg[c] = "first"
    if "in_preshow" in panel.columns and by_show:
        agg["in_preshow"] = "max"

    out = panel.groupby(group_keys, as_index=False).agg(agg)
    return out.sort_values(group_keys).reset_index(drop=True)

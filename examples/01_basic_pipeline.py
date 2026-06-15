"""
01_basic_pipeline.py — end-to-end runnable example on synthetic data.

This script demonstrates the full poseidon-weather library on a small
synthetic dataset: 3 shows × 5 cities × 365 days, with a planted
weather→ad-performance signal (temperature helps one show, sunshine
hurts another at a 3-day lag, severe weather hurts everyone).

Running it:
    cd examples/
    python3 01_basic_pipeline.py

Outputs land in `examples/figures/`:
    01_correlation_heatmap.png
    02_top_correlations.png
    03_lag_curve.png
    04_regression_summary.txt
    05_scatter.png
"""
from __future__ import annotations
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# Allow `python3 01_basic_pipeline.py` to find the poseidon package
# whether run from the repo root or from the examples/ directory.
_HERE = Path(__file__).parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from poseidon import weather, join, correlate, lag, regression, viz

warnings.filterwarnings("ignore")

OUT_DIR = _HERE / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# 1. Synthetic data
# ----------------------------------------------------------------------------
# The planted DGP (data-generating process):
#   purchases[i,t] = base[i,show,t]
#                    + 0.4 * (temperature_2m_mean[t,c] - 60)        (show=Mesmerica)
#                    - 0.2 * sunshine_duration[t-3, c]               (show=Mesmerica)
#                    + 0.3 * (precipitation_sum[t-1, c] > 0.5)      (show=Beautifica)
#                    - 0.5 * severe_flag[t, c]                       (all shows)
#                    + 0.1 * dow_dummy
#                    + N(0, 1.5) noise
# where i = row, c = city, t = day.

def build_synthetic(rng: np.random.Generator, n_days: int = 365, n_cities: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a (synthetic ad panel, synthetic weather panel) pair."""
    cities = [
        ("AURORA_N", 47.0, -122.0),
        ("BIRMINGHAM", 33.5, -86.8),
        ("CARSON_CITY", 39.2, -119.8),
        ("DES_MOINES", 41.6, -93.6),
        ("EAU_CLAIRE", 44.8, -91.5),
    ][:n_cities]
    shows = ["Mesmerica", "Beautifica", "Astronomica"]

    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    # Per-city baselines (intercepts) — just decoration for the synthetic.
    city_base = {c[0]: rng.normal(0, 0.5) for c in cities}

    # Generate synthetic weather
    weather_records: list[dict] = []
    for slug, lat, lon in cities:
        # Use lat to roughly drive baseline temperature
        t_mean = 55 - 0.5 * abs(lat - 40) + 20 * np.sin(np.linspace(0, 4 * np.pi, n_days))
        t_mean = t_mean + rng.normal(0, 4, n_days)
        records = {
            "date": dates,
            "city_slug": slug,
            "lat": lat,
            "lon": lon,
            "temperature_2m_mean": t_mean,
            "temperature_2m_min": t_mean - rng.uniform(8, 14, n_days),
            "temperature_2m_max": t_mean + rng.uniform(8, 14, n_days),
            "precipitation_sum": np.clip(rng.exponential(0.1, n_days), 0, None),
            "rain_sum": np.clip(rng.exponential(0.08, n_days), 0, None),
            "snowfall_sum": np.clip(rng.exponential(0.05, n_days) * (t_mean < 32), 0, None),
            "wind_speed_10m_max": rng.uniform(2, 25, n_days),
            "wind_gusts_10m_max": rng.uniform(5, 40, n_days),
            "weather_code": rng.choice([0, 1, 2, 3, 61, 63, 71, 95], n_days, p=[0.4, 0.2, 0.15, 0.1, 0.07, 0.04, 0.03, 0.01]),
            "sunrise": pd.to_datetime(dates) + pd.Timedelta(hours=6),
            "sunset": pd.to_datetime(dates) + pd.Timedelta(hours=18),
            "sunshine_duration": rng.uniform(0, 36000, n_days),
            "shortwave_radiation_sum": rng.uniform(5, 30, n_days),
            "cloud_cover_mean": rng.uniform(0, 100, n_days),
            "relative_humidity_2m_mean": rng.uniform(20, 95, n_days),
            "apparent_temperature_mean": t_mean + rng.normal(0, 3, n_days),
        }
        df = pd.DataFrame(records)
        weather_records.append(df)
    weather_df = pd.concat(weather_records, ignore_index=True)
    weather_df = weather.add_daylight_hours(weather_df)
    weather_df = weather.add_severe_flag(weather_df)

    # Generate ad panel
    ad_rows: list[dict] = []
    for slug, lat, lon in cities:
        for show in shows:
            cw = weather_df[weather_df["city_slug"] == slug].sort_values("date").reset_index(drop=True)
            for t in range(n_days):
                base = 10 + city_base[slug] + 2 * np.sin(2 * np.pi * t / 7)  # weekly cycle
                # Planted effects
                t_eff = cw["temperature_2m_mean"].iloc[t]
                # 3-day lag for sunshine on Mesmerica
                ss_lag3 = cw["sunshine_duration"].iloc[max(0, t - 3)] if t >= 3 else cw["sunshine_duration"].iloc[0]
                precip_lag1 = cw["precipitation_sum"].iloc[max(0, t - 1)] if t >= 1 else cw["precipitation_sum"].iloc[0]
                severe = cw["severe_flag"].iloc[t]
                noise = rng.normal(0, 1.5)
                mu = (
                    base
                    + (0.4 * (t_eff - 60) if show == "Mesmerica" else 0)
                    - (0.0001 * ss_lag3 if show == "Mesmerica" else 0)
                    + (0.3 * (precip_lag1 > 0.5) if show == "Beautifica" else 0)
                    - 0.5 * severe
                )
                purchases = max(0.0, mu + noise)
                impressions = max(100.0, 200 * (1 + 0.5 * (t_eff - 60) / 30) + rng.normal(0, 20))
                spend = 50 + 0.1 * purchases + rng.normal(0, 5)
                link_clicks = max(0.0, impressions * 0.02 + rng.normal(0, 3))
                ad_rows.append({
                    "date": cw["date"].iloc[t],
                    "city_slug": slug,
                    "show": show,
                    "spend": spend,
                    "purchases": purchases,
                    "impressions": impressions,
                    "link_clicks": link_clicks,
                })
    ads_df = pd.DataFrame(ad_rows)
    return ads_df, weather_df


# ----------------------------------------------------------------------------
# 2. Build the joined panel
# ----------------------------------------------------------------------------
def main() -> None:
    rng = np.random.default_rng(20260615)
    print("[1/5] Building synthetic ad + weather panels (3 shows × 5 cities × 365 days)...")
    ads_df, weather_df = build_synthetic(rng)
    print(f"      ads:    {len(ads_df):,} rows  ({ads_df['city_slug'].nunique()} cities × {ads_df['show'].nunique()} shows × {ads_df['date'].nunique()} days)")
    print(f"      weather:{len(weather_df):,} rows  ({weather_df['city_slug'].nunique()} cities × {weather_df['date'].nunique()} days)")

    print("\n[2/5] Joining ads with weather (computing roas, ctr_pct)...")
    panel = join.panel_with_weather(ads_df, weather_df)
    print(f"      joined: {len(panel):,} rows, weather coverage: {panel['temperature_2m_mean'].notna().mean():.1%}")

    # ----------------------------------------------------------------------------
    # 3. Correlations
    # ----------------------------------------------------------------------------
    print("\n[3/5] Computing weather×performance correlations (per show)...")
    corr = correlate.weather_perf_correlations(
        panel, groupby=["show"], min_n=100,
    )
    print(corr.sort_values(["show", "perf_var", "r"], key=lambda s: s.abs() if s.name == "r" else s, ascending=[True, True, False])
            .groupby(["show", "perf_var"]).head(3).to_string(index=False))

    print("\n      Heatmap of correlations for purchases ...")
    fig = correlate.overall_correlation_heatmap(
        panel, perf_vars=["purchases"],
        title="Weather × purchases (synthetic) — Pearson r",
        save_path=str(OUT_DIR / "01_correlation_heatmap.png"),
    )
    plt.close(fig)

    print("      Top correlations bar chart (purchases) ...")
    fig = viz.top_correlations_bar(
        corr, perf_var="purchases", top_k=8,
        save_path=str(OUT_DIR / "02_top_correlations.png"),
    )
    plt.close(fig)

    # ----------------------------------------------------------------------------
    # 4. Lag analysis
    # ----------------------------------------------------------------------------
    print("\n[4/5] Lag analysis: temperature_2m_mean → purchases (show=Mesmerica)...")
    panel_show = panel[panel["show"] == "Mesmerica"].copy()
    lag_df = lag.lag_correlations(
        panel_show,
        weather_vars=["temperature_2m_mean", "sunshine_duration", "precipitation_sum", "severe_flag"],
        perf_vars=["purchases"],
        lags=[0, 1, 2, 3, 5, 7, 10, 14],
        groupby=["city_slug"],
    )
    print(lag_df.sort_values(["city_slug", "weather_var", "lag"]).to_string(index=False))

    print("\n      Lag curve for one city ...")
    one_city = lag_df[lag_df["city_slug"] == "AURORA_N"]
    fig = viz.lag_curve(
        one_city, "temperature_2m_mean", "purchases",
        title="AURORA_N: temperature_2m_mean → purchases (lag 0..14d)",
        save_path=str(OUT_DIR / "03_lag_curve.png"),
    )
    plt.close(fig)

    # ----------------------------------------------------------------------------
    # 5. Regression
    # ----------------------------------------------------------------------------
    print("\n[5/5] OLS regression: purchases ~ weather (with DOW + city FE)...")
    predictors = [
        "temperature_2m_mean", "temperature_2m_min", "temperature_2m_max",
        "precipitation_sum", "sunshine_duration", "cloud_cover_mean",
        "severe_flag", "daylight_hours",
    ]
    fit = regression.ols_weather(
        panel, target="purchases", predictors=predictors,
        add_dow=True, add_city_fe=True,
    )
    summary = fit.summary()
    print(summary)
    (OUT_DIR / "04_regression_summary.txt").write_text(summary + "\n")

    # ----------------------------------------------------------------------------
    # 6. Scatter of the planted effect
    # ----------------------------------------------------------------------------
    print("\n[6/6] Scatter: purchases vs temperature_2m_mean (show=Mesmerica, AURORA_N)...")
    sub = panel[(panel["show"] == "Mesmerica") & (panel["city_slug"] == "AURORA_N")].copy()
    fig = viz.scatter_with_fit(
        sub, x="temperature_2m_mean", y="purchases",
        title="AURORA_N / Mesmerica: purchases vs temperature",
        save_path=str(OUT_DIR / "05_scatter.png"),
    )
    plt.close(fig)

    print(f"\nAll outputs written to: {OUT_DIR}")
    for f in sorted(OUT_DIR.glob("*")):
        print(f"  {f.name}  ({f.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

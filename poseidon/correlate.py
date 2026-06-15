"""
correlate.py — Pearson correlation between weather variables and ad performance.

The analytical question: "for each (show, city), which weather variables
have the strongest linear association with ad performance?"  This module
answers that with the simplest possible test (Pearson r + p-value) and
returns a tidy DataFrame.

For the more sophisticated "with what lag does weather predict ad
performance", see `lag.py`.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from typing import Iterable


# Default weather variables we test against ad performance.
# These are the ones Open-Meteo returns in the default daily block.
DEFAULT_WEATHER_VARS: list[str] = [
    "temperature_2m_mean", "temperature_2m_min", "temperature_2m_max",
    "precipitation_sum", "rain_sum", "snowfall_sum",
    "wind_speed_10m_max", "wind_gusts_10m_max",
    "sunshine_duration", "shortwave_radiation_sum",
    "cloud_cover_mean", "relative_humidity_2m_mean",
    "apparent_temperature_mean", "daylight_hours", "severe_flag",
]

# Default ad-performance variables to test.
DEFAULT_PERF_VARS: list[str] = ["spend", "purchases", "roas", "ctr_pct"]


def pearson(a: np.ndarray, b: np.ndarray) -> tuple[float, float, int]:
    """
    Pearson r + p-value with NaN handling.  Returns (r, p, n_used).
    Returns (NaN, NaN, 0) if either series is empty or constant.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    n = len(a)
    if n < 3:
        return (np.nan, np.nan, n)
    if np.std(a) == 0 or np.std(b) == 0:
        return (np.nan, np.nan, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r, p = stats.pearsonr(a, b)
    return (float(r), float(p), int(n))


def weather_perf_correlations(
    panel: pd.DataFrame,
    weather_vars: Iterable[str] | None = None,
    perf_vars: Iterable[str] | None = None,
    groupby: list[str] | None = None,
    min_n: int = 30,
) -> pd.DataFrame:
    """
    Compute Pearson correlations between every (weather_var, perf_var)
    pair, optionally grouped by (show, city) etc.

    Parameters
    ----------
    panel : pd.DataFrame
        Output of `join.panel_with_weather`.
    weather_vars, perf_vars : iterables of str
        Variables to cross.  Defaults are the common ones.
    groupby : list of str, optional
        If given (e.g. ["show", "city_slug"]), correlations are computed
        within each group.  If None, correlations are computed on the
        whole panel.
    min_n : int
        Skip groups with fewer than this many non-null observations.

    Returns
    -------
    pd.DataFrame
        One row per (groupby) × (weather_var) × (perf_var), with columns
        `r`, `p`, `n`.  If `groupby` is None, groupby columns are omitted.
    """
    weather_vars = list(weather_vars) if weather_vars is not None else list(DEFAULT_WEATHER_VARS)
    perf_vars = list(perf_vars) if perf_vars is not None else list(DEFAULT_PERF_VARS)
    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])

    # Restrict to columns that actually exist
    weather_vars = [v for v in weather_vars if v in panel.columns]
    perf_vars = [v for v in perf_vars if v in panel.columns]
    if not weather_vars or not perf_vars:
        return pd.DataFrame(columns=(groupby or []) + ["weather_var", "perf_var", "r", "p", "n"])

    rows: list[dict] = []

    if groupby is None:
        for w in weather_vars:
            for p in perf_vars:
                r, pval, n = pearson(panel[w].values, panel[p].values)
                if n >= min_n:
                    rows.append({"weather_var": w, "perf_var": p, "r": r, "p": pval, "n": n})
    else:
        for keys, sub in panel.groupby(groupby, dropna=False):
            keys = keys if isinstance(keys, tuple) else (keys,)
            if len(sub) < min_n:
                continue
            for w in weather_vars:
                for p in perf_vars:
                    r, pval, n = pearson(sub[w].values, sub[p].values)
                    if n >= min_n:
                        rows.append({**dict(zip(groupby, keys)), "weather_var": w, "perf_var": p, "r": r, "p": pval, "n": n})

    return pd.DataFrame(rows)


def overall_correlation_heatmap(
    panel: pd.DataFrame,
    weather_vars: Iterable[str] | None = None,
    perf_vars: Iterable[str] | None = None,
    figsize: tuple[float, float] = (10, 8),
    save_path: str | None = None,
    title: str = "Weather × Ad Performance — Pearson r",
):
    """
    Build a heatmap of Pearson r values (one row per weather var, one
    column per perf var), annotated with the r value and starred where
    p < 0.05.  Returns the matplotlib figure.
    """
    import matplotlib.pyplot as plt

    weather_vars = list(weather_vars) if weather_vars is not None else list(DEFAULT_WEATHER_VARS)
    perf_vars = list(perf_vars) if perf_vars is not None else list(DEFAULT_PERF_VARS)
    weather_vars = [v for v in weather_vars if v in panel.columns]
    perf_vars = [v for v in perf_vars if v in panel.columns]

    rmat = np.full((len(weather_vars), len(perf_vars)), np.nan)
    pmat = np.full_like(rmat, np.nan)
    for i, w in enumerate(weather_vars):
        for j, p in enumerate(perf_vars):
            r, pval, _ = pearson(panel[w].values, panel[p].values)
            rmat[i, j] = r
            pmat[i, j] = pval

    fig, ax = plt.subplots(figsize=figsize)
    vmax = np.nanmax(np.abs(rmat)) or 0.5
    im = ax.imshow(rmat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(perf_vars)))
    ax.set_xticklabels(perf_vars, rotation=30, ha="right")
    ax.set_yticks(range(len(weather_vars)))
    ax.set_yticklabels(weather_vars)
    for i in range(len(weather_vars)):
        for j in range(len(perf_vars)):
            r = rmat[i, j]
            p = pmat[i, j]
            if np.isnan(r):
                continue
            sig = "★" if (not np.isnan(p) and p < 0.05) else ""
            color = "white" if abs(r) > 0.5 * vmax else "black"
            ax.text(j, i, f"{r:+.2f}{sig}", ha="center", va="center", color=color, fontsize=9)
    plt.colorbar(im, ax=ax, label="Pearson r")
    ax.set_title(title, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig

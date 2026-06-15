"""
lag.py — find the optimal lag between a weather event and an ad-day response.

Why lag analysis matters: ad performance on day `t` is often driven by
weather on day `t`, but sometimes by weather on day `t-1`, `t-2`, or
even `t-7` (weekly cycle).  A naive day-0 correlation can completely
miss a real effect that "ramps in" over a few days (think: a heatwave
sends people indoors to browse, the spend effect shows up the next day).

The function `lag_correlations` cross-correlates each weather variable
against each performance variable at a configurable set of lags, then
returns a tidy DataFrame.

Method
------
For each (weather_var, perf_var, lag) triple, we shift the weather
column BACK by `lag` days within each (city_slug, show) group — i.e.
`weather_t_lag = weather[t - lag]`.  This is the right direction if
we believe "weather on day t-lag drives ad outcomes on day t".  For the
opposite causal direction, swap weather and perf in the call.

The correlation is Pearson (linear) — see `correlate.pearson` for
caveats.  For non-linear or seasonal effects, use the regression module
or a GAM.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Iterable
from scipy import stats

from .correlate import pearson, DEFAULT_WEATHER_VARS, DEFAULT_PERF_VARS


DEFAULT_LAGS: list[int] = [0, 1, 2, 3, 5, 7, 10, 14]


def lag_correlations(
    panel: pd.DataFrame,
    weather_vars: Iterable[str] | None = None,
    perf_vars: Iterable[str] | None = None,
    lags: Iterable[int] | None = None,
    groupby: list[str] | None = None,
    min_n: int = 30,
) -> pd.DataFrame:
    """
    Compute lagged Pearson correlations.

    Parameters
    ----------
    panel : pd.DataFrame
        Output of `join.panel_with_weather`.
    weather_vars, perf_vars : iterables of str
        Variables to test.  Defaults to the standard sets.
    lags : iterable of int
        Lags (in days) to test.  Positive lag means "weather on day
        t-lag drives ad outcomes on day t".  Defaults to
        `[0, 1, 2, 3, 5, 7, 10, 14]`.
    groupby : list of str, optional
        If given, compute within each group.
    min_n : int
        Skip groups smaller than this.

    Returns
    -------
    pd.DataFrame
        One row per (groupby) × (weather_var) × (perf_var) × (lag) with
        `r`, `p`, `n`.
    """
    weather_vars = list(weather_vars) if weather_vars is not None else list(DEFAULT_WEATHER_VARS)
    perf_vars = list(perf_vars) if perf_vars is not None else list(DEFAULT_PERF_VARS)
    lags = list(lags) if lags is not None else list(DEFAULT_LAGS)
    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.sort_values(["city_slug", "show", "date"] if "show" in panel.columns else ["city_slug", "date"])

    weather_vars = [v for v in weather_vars if v in panel.columns]
    perf_vars = [v for v in perf_vars if v in panel.columns]
    if not weather_vars or not perf_vars:
        return pd.DataFrame(columns=(groupby or []) + ["weather_var", "perf_var", "lag", "r", "p", "n"])

    # For grouping the lag-shift: if a show column is present, group on
    # (city_slug, show); otherwise (city_slug).  This matters because
    # shifting across shows would mix different campaigns.
    shift_keys = [k for k in (groupby or []) if k in {"city_slug", "show"}] or ["city_slug"]

    rows: list[dict] = []

    def _compute(sub: pd.DataFrame, key_dict: dict) -> None:
        if len(sub) < min_n:
            return
        sub = sub.sort_values("date")
        for w in weather_vars:
            for lag in lags:
                if lag == 0:
                    wv = sub[w].values
                else:
                    wv = sub.groupby(shift_keys, group_keys=False)[w].shift(lag).values
                for p in perf_vars:
                    r, pval, n = pearson(wv, sub[p].values)
                    if n >= min_n:
                        rows.append({**key_dict, "weather_var": w, "perf_var": p, "lag": lag, "r": r, "p": pval, "n": n})

    if groupby is None:
        _compute(panel, {})
    else:
        for keys, sub in panel.groupby(groupby, dropna=False):
            keys = keys if isinstance(keys, tuple) else (keys,)
            _compute(sub, dict(zip(groupby, keys)))

    return pd.DataFrame(rows)


def best_lag_per_pair(
    lag_df: pd.DataFrame,
    by: list[str] | None = None,
    prefer: str = "abs",
) -> pd.DataFrame:
    """
    From a long lag-correlation DataFrame, pick the lag with the largest
    |r| (or largest r, or most negative r) for each (weather_var, perf_var)
    pair — optionally per group.

    Parameters
    ----------
    lag_df : pd.DataFrame
        Output of `lag_correlations`.
    by : list of str, optional
        Grouping columns (e.g. ["show", "city_slug"]).
    prefer : {"abs", "pos", "neg"}
        Whether to maximize |r|, r, or -r.

    Returns
    -------
    pd.DataFrame
        One row per (by) × (weather_var, perf_var) with `best_lag`,
        `best_r`, `best_p`.
    """
    if prefer not in {"abs", "pos", "neg"}:
        raise ValueError("prefer must be 'abs', 'pos', or 'neg'")
    df = lag_df.copy()
    if prefer == "abs":
        df["_score"] = df["r"].abs()
        ascending = False
    elif prefer == "pos":
        df["_score"] = df["r"]
        ascending = False
    else:
        df["_score"] = -df["r"]
        ascending = False
    if by:
        idx = df.groupby(by + ["weather_var", "perf_var"])["_score"].idxmax()
    else:
        idx = df.groupby(["weather_var", "perf_var"])["_score"].idxmax()
    best = df.loc[idx].drop(columns=["_score"]).rename(columns={"lag": "best_lag", "r": "best_r", "p": "best_p"})
    return best.sort_values(by + ["weather_var", "perf_var"] if by else ["weather_var", "perf_var"]).reset_index(drop=True)

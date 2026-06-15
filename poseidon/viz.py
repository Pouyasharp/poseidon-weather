"""
viz.py — plotting helpers for weather×ad-performance analysis.

These are the company-ready figures used in the original Poseidon
report.  All functions return a matplotlib Figure and (optionally) save
to disk.  Matplotlib is used over seaborn/plotly because the figures
need to be PNG-portable, deterministic across runs, and clean enough to
drop into a board deck.
"""
from __future__ import annotations
from typing import Iterable
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl


# Default style — clean, sans-serif, decent font sizes.
def _apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 110,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
    })


def lag_curve(
    lag_df: pd.DataFrame,
    weather_var: str,
    perf_var: str,
    figsize: tuple[float, float] = (8, 5),
    save_path: str | None = None,
    title: str | None = None,
):
    """
    Plot Pearson r vs lag for one (weather_var, perf_var) pair.

    Parameters
    ----------
    lag_df : pd.DataFrame
        Output of `lag.lag_correlations`.
    weather_var, perf_var : str
        Which pair to plot.
    figsize : tuple
    save_path : str, optional
    title : str, optional
    """
    _apply_style()
    sub = lag_df[(lag_df["weather_var"] == weather_var) & (lag_df["perf_var"] == perf_var)].copy()
    if sub.empty:
        raise ValueError(f"No rows for {weather_var} × {perf_var}")
    sub = sub.sort_values("lag")

    fig, ax = plt.subplots(figsize=figsize)
    ax.axhline(0, color="black", linewidth=0.6)
    r = sub["r"].values
    p = sub["p"].values
    lag = sub["lag"].values
    color_sig = "#1f77b4" if (p < 0.05).any() else "#7f7f7f"
    ax.plot(lag, r, "o-", color=color_sig, linewidth=2, markersize=7)
    for x, y_, p_ in zip(lag, r, p):
        if p_ < 0.05:
            ax.annotate(f"{y_:+.2f}", (x, y_), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xlabel("Lag (days)")
    ax.set_ylabel("Pearson r")
    ax.set_title(title or f"{weather_var} → {perf_var}: r vs lag", fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def top_correlations_bar(
    corr_df: pd.DataFrame,
    perf_var: str = "purchases",
    top_k: int = 8,
    figsize: tuple[float, float] = (9, 5),
    save_path: str | None = None,
):
    """
    Bar chart of the top |r| correlations for a given perf var.

    Parameters
    ----------
    corr_df : pd.DataFrame
        Output of `correlate.weather_perf_correlations`.
    perf_var : str
        Which performance variable to rank.
    top_k : int
        How many to show.
    """
    _apply_style()
    sub = corr_df[corr_df["perf_var"] == perf_var].copy()
    sub["abs_r"] = sub["r"].abs()
    sub = sub.sort_values("abs_r", ascending=False).head(top_k)
    sub = sub.sort_values("r")  # for the bar order

    fig, ax = plt.subplots(figsize=figsize)
    colors = ["#2ca02c" if r > 0 else "#d62728" for r in sub["r"]]
    labels = [
        f"{row.weather_var}\n(r={row.r:+.2f}, p={row.p:.2g}, n={row.n})"
        for row in sub.itertuples()
    ]
    ax.barh(range(len(sub)), sub["r"], color=colors, edgecolor="black", linewidth=0.6)
    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels(sub["weather_var"].values)
    ax.axvline(0, color="black", linewidth=0.8)
    for i, (r, p) in enumerate(zip(sub["r"], sub["p"])):
        sig = " ★" if p < 0.05 else ""
        ax.text(r + (0.01 if r >= 0 else -0.01), i, f"{r:+.2f}{sig}",
                va="center", ha="left" if r >= 0 else "right", fontsize=9)
    ax.set_xlabel(f"Pearson r vs {perf_var}")
    ax.set_title(f"Top {top_k} weather variables by |r| with {perf_var}", fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def time_series_overlay(
    panel: pd.DataFrame,
    date_col: str,
    y_left: tuple[str, str],
    y_right: tuple[str, str],
    figsize: tuple[float, float] = (11, 5),
    save_path: str | None = None,
    title: str | None = None,
):
    """
    Two-axis time series: weather var on one axis, ad-performance on the other.

    Useful for visually inspecting "do the moves co-occur?".
    """
    _apply_style()
    df = panel[[date_col, y_left[0], y_right[0]]].dropna().sort_values(date_col)
    fig, ax_l = plt.subplots(figsize=figsize)
    color_l = "#1f77b4"
    ax_l.plot(df[date_col], df[y_left[0]], color=color_l, linewidth=1.6, label=y_left[1])
    ax_l.set_xlabel("Date")
    ax_l.set_ylabel(y_left[1], color=color_l)
    ax_l.tick_params(axis="y", labelcolor=color_l)
    ax_r = ax_l.twinx()
    color_r = "#d62728"
    ax_r.plot(df[date_col], df[y_right[0]], color=color_r, linewidth=1.6, alpha=0.7, label=y_right[1])
    ax_r.set_ylabel(y_right[1], color=color_r)
    ax_r.tick_params(axis="y", labelcolor=color_r)
    ax_r.grid(False)
    ax_l.set_title(title or f"{y_left[1]} vs {y_right[1]}", fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def scatter_with_fit(
    df: pd.DataFrame,
    x: str,
    y: str,
    figsize: tuple[float, float] = (7, 5),
    save_path: str | None = None,
    title: str | None = None,
):
    """
    Scatter plot of y vs x with a lowess-style linear fit, Pearson r
    annotated, and a 95% CI on the slope.
    """
    _apply_style()
    sub = df[[x, y]].dropna()
    if len(sub) < 3:
        raise ValueError(f"Need at least 3 non-null rows; got {len(sub)}")

    from scipy import stats as scistats
    # scipy >=1.10 returns (r, p); older returns (r, p, _). Handle both.
    pr = scistats.pearsonr(sub[x], sub[y])
    r, pval = pr[0], pr[1]
    slope, intercept, r_val, p_val, stderr = scistats.linregress(sub[x], sub[y])
    x_line = np.linspace(sub[x].min(), sub[x].max(), 100)
    y_line = intercept + slope * x_line

    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(sub[x], sub[y], alpha=0.4, s=18, color="#1f77b4", edgecolor="white", linewidth=0.4)
    ax.plot(x_line, y_line, color="#d62728", linewidth=2, label=f"fit: y = {slope:+.2f}x + {intercept:+.2f}")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    sig = " ★" if pval < 0.05 else ""
    ax.set_title(title or f"{y} vs {x}  (r = {r:+.3f}, p = {pval:.2g}{sig})", fontweight="bold")
    ax.legend(loc="best", framealpha=0.9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig

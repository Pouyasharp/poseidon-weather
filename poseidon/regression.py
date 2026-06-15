"""
regression.py — formal OLS of ad performance on weather, with optional
controls (day-of-week, city fixed effects, etc).

Use this AFTER `correlate` and `lag` to ask the question "if I
condition on the controls, does the weather coefficient survive?" — the
result is a test of robustness, not discovery.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass
class OLSResult:
    """A tidy wrapper around statsmodels OLS results."""
    r2: float
    r2_adj: float
    n: int
    aic: float
    bic: float
    f_pvalue: float
    params: pd.DataFrame  # columns: variable, coef, std_err, t, pval, ci_lo, ci_hi

    def summary(self) -> str:
        """One-screen text summary suitable for printing or logging."""
        lines = [
            f"  R²      = {self.r2:.4f}  (adj {self.r2_adj:.4f})",
            f"  n       = {self.n}",
            f"  AIC     = {self.aic:.2f}   BIC = {self.bic:.2f}",
            f"  F p-val = {self.f_pvalue:.4g}",
            "",
            f"  {'var':30s} {'coef':>10s} {'se':>10s} {'t':>8s} {'p':>10s}",
        ]
        for _, row in self.params.iterrows():
            sig = "  ★" if row["pval"] < 0.05 else ""
            lines.append(
                f"  {row['variable']:30s} {row['coef']:>+10.4f} {row['std_err']:>10.4f} "
                f"{row['t']:>+8.3f} {row['pval']:>10.4g}{sig}"
            )
        return "\n".join(lines)


def ols_weather(
    panel: pd.DataFrame,
    target: str,
    predictors: Sequence[str],
    add_dow: bool = True,
    add_city_fe: bool = True,
    add_constant: bool = True,
) -> OLSResult:
    """
    OLS of `target` on `predictors` (weather vars), with optional
    day-of-week dummies and city fixed effects.

    Parameters
    ----------
    panel : pd.DataFrame
        Output of `join.panel_with_weather`.
    target : str
        Outcome column (e.g. "purchases", "roas").
    predictors : sequence of str
        Weather columns to use as predictors.
    add_dow : bool
        Add day-of-week dummies.
    add_city_fe : bool
        Add city fixed effects (one-hot of `city_slug`).
    add_constant : bool
        Add intercept.  Almost always True unless you have a strong
        reason (e.g. you're including a full set of category dummies).

    Returns
    -------
    OLSResult
    """
    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.dropna(subset=[target] + [p for p in predictors if p in panel.columns])

    X_parts: list[pd.DataFrame] = []
    var_names: list[str] = []
    for p in predictors:
        if p in panel.columns:
            X_parts.append(panel[[p]])
            var_names.append(p)
    if add_dow and "date" in panel.columns:
        dow = pd.get_dummies(panel["date"].dt.dayofweek, prefix="dow", drop_first=True).astype(float)
        X_parts.append(dow)
        var_names.extend(dow.columns.tolist())
    if add_city_fe and "city_slug" in panel.columns:
        fe = pd.get_dummies(panel["city_slug"], prefix="city", drop_first=True).astype(float)
        X_parts.append(fe)
        var_names.extend(fe.columns.tolist())
    if not X_parts:
        raise ValueError("No predictors available; check column names.")

    X = pd.concat(X_parts, axis=1)
    X.columns = var_names
    if add_constant:
        X = sm.add_constant(X, has_constant="add")
    y = panel[target].astype(float).values

    model = sm.OLS(y, X, missing="drop")
    fit = model.fit()

    params_df = pd.DataFrame({
        "variable": X.columns,
        "coef": fit.params.values,
        "std_err": fit.bse.values,
        "t": fit.tvalues.values,
        "pval": fit.pvalues.values,
        "ci_lo": fit.conf_int().iloc[:, 0].values,
        "ci_hi": fit.conf_int().iloc[:, 1].values,
    })
    return OLSResult(
        r2=float(fit.rsquared),
        r2_adj=float(fit.rsquared_adj),
        n=int(fit.nobs),
        aic=float(fit.aic),
        bic=float(fit.bic),
        f_pvalue=float(fit.f_pvalue),
        params=params_df,
    )


def stepwise_weather(
    panel: pd.DataFrame,
    target: str,
    predictor_pool: Sequence[str],
    add_dow: bool = True,
    add_city_fe: bool = True,
    criterion: str = "aic",
    max_steps: int = 50,
) -> tuple[OLSResult, list[str]]:
    """
    Forward stepwise selection on `predictor_pool` by AIC (or BIC).

    At each step, add the predictor that most reduces the criterion.
    Stop when no candidate improves the criterion.  Returns the final
    fit and the ordered list of selected predictors.

    Use with caution: stepwise AIC selection on observational data
    inflates Type-I error and produces over-confident CIs.  Always
    validate the final model on a holdout or with bootstrap.
    """
    selected: list[str] = []
    remaining = list(predictor_pool)
    last_result: OLSResult | None = None

    for _ in range(max_steps):
        best_score = np.inf
        best_p: str | None = None
        for p in remaining:
            try:
                r = ols_weather(panel, target, selected + [p], add_dow=add_dow, add_city_fe=add_city_fe)
            except Exception:
                continue
            score = r.aic if criterion == "aic" else r.bic
            if score < best_score:
                best_score = score
                best_p = p
                last_result = r
        if best_p is None or (last_result is not None and selected):
            # Check that the best score beats the previous model
            prev = ols_weather(panel, target, selected, add_dow=add_dow, add_city_fe=add_city_fe) if selected else None
            if prev is not None:
                prev_score = prev.aic if criterion == "aic" else prev.bic
                if best_score >= prev_score:
                    break
        selected.append(best_p)
        remaining.remove(best_p)
        if not remaining:
            break
    if last_result is None:
        raise RuntimeError("Stepwise selection failed: no model could be fit.")
    return last_result, selected

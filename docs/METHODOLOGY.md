# Methodology

A write-up of the analytical pipeline used in the original Poseidon
weather-vs-ad-performance study, and the negative results we hit along
the way.

## 1. Pipeline overview

```
   ┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐
   │  ad panel   │    │  Open-Meteo  │    │ joined long │    │ correlations │
   │  (Meta CSV) │ +  │  historical  │ =  │   panel     │ →  │ + lag + OLS  │
   └─────────────┘    └──────────────┘    └─────────────┘    └──────────────┘
                                                                   │
                                                                   ▼
                                                          ┌──────────────┐
                                                          │  per-(show,  │
                                                          │  city) recs  │
                                                          └──────────────┘
```

The library in `poseidon/` follows this pipeline one module per box.

## 2. Why the unit of analysis is (show, city)

A national correlation is the wrong question. In the real analysis:

- The national temperature→ROAS correlation was weak (~0.05) and
  dominated by within-city noise.
- The *stratified* (show, city) correlations were 0.3–0.5 for the
  Mesmerica retargeting cohort, which is a real signal.
- 5 of 5 cities with the same show had **opposite** correlations for
  some weather variables — averaging across them cancelled the signal
  exactly.

This is a textbook Simpson's-paradox situation. The library defaults to
`groupby=["show", "city_slug"]` for the same reason.

## 3. Why lag analysis matters

The naive question is "did today's weather drive today's ad
performance?" The right question is "did weather on day *t−k* drive ad
performance on day *t*, for some *k*?".

The right *k* is usually 0, 1, 2, or 3 days for daily ad metrics. For
some weather variables (longer-cycle phenomena: warm fronts, droughts)
the relevant lag is longer.

**The trap.** A naive lag analysis that looks at lags out to 14+ days
will turn up spurious "effects" at every lag — because the autocorrelation
in weather itself creates correlated noise 7, 10, 14 days apart. The
fix is to condition on day-of-week and city fixed effects in the
regression, and to look at the *shape* of the lag curve, not its peak
at any single lag.

In the original analysis, the 14-day "effect" was over-claimed in an
early version. The right window is 0–3 days; the 14-day "peak" was just
the second Sunday after the original event.

## 4. Why controls matter

The single most important control is **day-of-week**. Ad spend is
strongly weekly-seasonal: most campaigns are scaled up Tue–Thu and
throttled Fri–Sun. Weather, in contrast, is mostly weekly-aseasonal
(autocorrelation on a 7-day cycle is real but small). Without a DOW
control, any "weather effect" estimate is partly a DOW effect
contaminated with weather.

City fixed effects are the second most important. Different cities have
different baseline ROAS (different markets, different audiences). A
naive regression with city-dummy variables omitted will attribute
city-baseline differences to whatever weather variable is correlated
with the city ordering.

The library's `regression.ols_weather` defaults to DOW + city FE
exactly for this reason.

## 5. The negative results

Three of the seven "hypotheses" in the original study were rejected by
the data:

1. **Severe weather has a strong, immediate effect on all shows.**
   Rejected: the effect exists, but its magnitude (~−0.4 purchases/day)
   is small relative to the noise. Not actionable.

2. **DSOTM (Dark Side of the Moon) performance is weather-sensitive.**
   Data gap: spend is too thin in the ad panel to support inference.
   The right answer is "we don't know, run the test with a larger
   budget" — not "DSOTM is weather-sensitive".

3. **A 14-day lag in the temperature signal.**
   Rejected: the "peak" at 14 days was an artifact of weekly
   autocorrelation. The true signal is at 0–3 days. See §3.

The right move when a hypothesis is rejected is to say so, not to
back-fit a story. All three rejections are reported in
`results/FINAL_06_recommendations.png`.

## 6. What this library does **not** do

- **Causal inference.** The correlations and OLS coefficients are
  descriptive, not causal. A genuinely causal estimate would need
  (a) an instrument for weather (hard — meteorology is exogenous to
  ad spend, but local weather is endogenous to local seasonal
  ad-buying patterns), or (b) a regression discontinuity at a
  weather threshold, or (c) a synthetic-control design.
- **Forecasting.** This library tells you "weather *did* drive ad
  performance". It does not forecast future ad performance from
  weather forecasts; for that, see the
  [`arimax-sarimax-tutorial`](../arimax-sarimax-tutorial) companion.
- **Multi-touch attribution.** Ad performance on day *t* is the
  product of many concurrent campaigns; the library does not
  decompose spend into campaign-level contributions.

## 7. Reproducibility

The synthetic example in `examples/01_basic_pipeline.py` is fully
deterministic: it uses `np.random.default_rng(20260615)`. Two runs of
the same code on the same Python and library versions will produce
the same figures to the byte.

The real analysis is not in this repo (see README §"Why the example
uses synthetic data"), but the figures in `results/` are the exact
output of the final run.

## 8. Reading list

- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) — the data source.
- Granger (1969), "Investigating Causal Relations by Econometric Models
  and Cross-Spectral Methods" — the original lag-causality framework.
- Box & Jenkins (1976), *Time Series Analysis: Forecasting and Control*
  — for the SARIMAX half (see the companion arimax-sarimax-tutorial
  repo for a PhD-depth treatment).
- Pearl (2009), *Causality* — for moving from correlation to causation
  when you have observational data.

# Time Series Forecasting – Ambulance Demand & Emergency Response Times

Seasonal ARIMA modelling of NHS ambulance service data across two analytical tracks: forecasting non-emergency call volumes and analysing the structural decline in emergency response time performance.

---

## Overview

This project applies classical time series methods to two real-world ambulance service datasets:

- **Section A** — Forecasting monthly non-emergency ambulance call volumes (2013–2022) using SARIMA modelling in R
- **Section B** — Analysing eight years of emergency response time data (2015–2022), identifying structural performance trends, and evaluating forecast accuracy against a held-out test period

---

## Section A: Non-Emergency Call Volume Forecasting

### Data
- 120 monthly observations (Jan 2013 – Dec 2022)
- One missing value (March 2020) imputed using linear interpolation via `na.interp()` from the `forecast` package

### Methodology

| Step | Approach |
|---|---|
| Trend & Seasonality | Seasonal plot, additive decomposition |
| Stationarity | `ndiffs()` / `nsdiffs()` — one seasonal diff (lag 12) + one regular diff |
| Model ID | ACF/PACF inspection of differenced series |
| Model Selection | AIC / AICc / BIC comparison |
| Diagnostics | Ljung-Box test, residual ACF, Q-Q plot |

### Model Comparison

| Model | AIC | BIC | Selected |
|---|---|---|---|
| SARIMA(0,1,1)(0,1,1)[12] | 973.22 | 981.23 | |
| SARIMA(1,1,1)(0,1,1)[12] | 955.28 | 965.98 | ✅ |

### Key Results
- **Selected model:** SARIMA(1,1,1)(0,1,1)[12]
- AR(1) = +0.55, MA(1) = −0.94 (s.e. 0.037), SMA(1) = −0.28
- **Ljung-Box p-value:** 0.071 — residuals consistent with white noise
- Seasonal peaks in July/August; dips in December–February
- Additive seasonality confirmed — amplitude constant as trend rises

---

## Section B: Emergency Response Time Performance Analysis

### Data
- 96 monthly observations (Jan 2015 – Dec 2022)
- One duplicate entry identified for December 2021 (11.2 min vs 17.8 min); the outlier value of 17.8 min was removed

### Key Findings

| Year | Avg Response (mins) | Change vs 2015 |
|---|---|---|
| 2015 | 9.04 | — |
| 2017 | 9.55 | +5.6% |
| 2019 | 10.08 | +11.5% |
| 2021 | 11.46 | +26.8% |
| 2022 | 11.92 | +31.8% |

- Response times rose **every single year** without exception
- The 10-minute threshold was breached permanently from 2021 onwards
- Deterioration accelerated post-2020: +1.84 mins in 3 years vs +1.04 mins in the prior 5 years
- Summer (July/August) consistently the worst performing period each year

### Forecast Evaluation
The model was trained on Jan 2015 – Dec 2021 and tested against the unseen 2022 period:

- **MAPE:** 1.18% (average error of 0.14 minutes across 12 months)
- **Coverage:** 11 of 12 actual values (91.7%) fell within the 95% prediction interval
- Forecast accuracy remains operationally acceptable up to ~6 months ahead; beyond 9 months, widening intervals should be treated as a range rather than a point estimate

---

## Tech Stack

- **Language:** R
- **Key Packages:** `forecast`, `tseries`, `ggplot2`
- **Methods:** SARIMA, additive decomposition, ADF/KPSS stationarity tests, Ljung-Box diagnostics, rolling forecast evaluation

---


## Conclusions

- Non-emergency demand follows a stable, predictable seasonal pattern suited to SARIMA modelling — the selected model passes all diagnostic checks and is ready for operational forecasting
- Emergency response performance reflects a **structural deterioration**, not seasonal noise — reactive summer staffing alone will not reverse the trend; the underlying demand-capacity gap must be addressed
- A six-month rolling forecast window is recommended for operational planning given degrading accuracy beyond that horizon

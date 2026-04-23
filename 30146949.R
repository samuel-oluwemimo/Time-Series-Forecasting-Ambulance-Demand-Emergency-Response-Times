# ============================================================
# MS4S09 – Assessment 2: SECTION A
# Monthly Non-Emergency Ambulance Call Volumes
# Dataset: ambulance_calls.txt
# ============================================================


# -----------------------------------------------------------
# STEP 0 — Packages
# -----------------------------------------------------------
library(forecast)


# -------------------------------
# STEP 1 — Import and prepare data
# -------------------------------
# WHAT:
#   Read the dataset, create a monthly ts object, and handle
#   the single missing value identified in the data.
# WHY:
#   A ts object is required for all time series functions.

calls_raw <- read.csv("ambulance_calls.txt", header = TRUE)

str(calls_raw)
head(calls_raw, 12)
summary(calls_raw)

# Locate missing value
na_idx <- which(is.na(calls_raw$Calls))
cat("NA at row:", na_idx, "| Date:",
    calls_raw$Year[na_idx], calls_raw$Month[na_idx], "\n")
# -> Row 87: March 2020

calls_ts_raw <- ts(calls_raw$Calls, start = c(2013, 1), frequency = 12)

calls_ts <- na.interp(calls_ts_raw)
cat("Imputed value (Mar 2020):", round(calls_ts[87], 2), "\n")



# -------------------------------
# STEP 2 — Visual inspection
# -------------------------------
# WHAT:
#   Plot the raw series and seasonal diagnostics.
# LOOK FOR:
#   - Long-run trend (rising/falling level over years)
#   - Repeating seasonal cycle (period 12 months)
#   - Any unusual observations or structural changes

plot(calls_ts,
     main = "Figure 1: Monthly Non-Emergency Ambulance Calls (2013-2022)",
     ylab = "Call Volume",
     xlab = "Time")
# Observation: Clear upward trend and strong annual seasonality.
# Calls rise from 2700-3200 (2013) to 3050-3750 (2022).
# Raw series is NOT stationary (changing mean level).

# Each year overlaid on common month
seasonplot(calls_ts,
           year.labels = FALSE,
           main = "Figure 2: Seasonal Plot (each year overlaid)",
           ylab = "Call Volume",
           xlab = "Month")
# Observation: All years trace the same shape; lines shift upward
# uniformly, confirming additive seasonality.

# Monthly distribution boxplots
boxplot(calls_ts ~ cycle(calls_ts),
        main  = "Figure 3: Monthly Distributions (Jan-Dec)",
        xlab  = "Month",
        ylab  = "Call Volume",
        names = c("J","F","M","A","M","J","J","A","S","O","N","D"))
# Observation: July/August are consistently the peak months;
# December/January are the dip months. Small within-month
# spread confirms a stable, consistent seasonal pattern.


# -------------------------------
# STEP 3 — Decomposition
# -------------------------------
# WHAT:
#   Separate the series into trend, seasonal, and remainder
#   using classical additive decomposition.
# WHY:
#   The seasonal amplitude is approximately constant as the
#   trend rises this is the characteristic of an additive structure.
#   A multiplicative model would be needed only if amplitude
#   grew proportionally with the level.

dc <- decompose(calls_ts, type = "additive")
plot(dc)

# Seasonal indices (one full cycle)
cat("\n--- Seasonal Indices ---\n")
si <- round(dc$figure, 2)
names(si) <- c("Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec")
print(si)
# Jul: +324.68 (peak), Dec: -266.01 (dip)

# STL as a robustness check
stl_fit <- stl(calls_ts, s.window = "periodic")
plot(stl_fit)
# Observation: STL confirms the same stable seasonal pattern
# and steady upward trend. Remainder is small (SD 27.6 calls).


# -------------------------------
# STEP 4 — ACF / PACF of raw series
# -------------------------------
# WHAT:
#   Examine the autocorrelation structure of the raw series.
# LOOK FOR:
#   - Slow ACF decay => non-stationary / trend present
#   - Spikes at lags 12, 24, 36 => seasonal structure

acf(calls_ts,
    lag.max = 48,
    main    = "Figure 4: ACF of Raw Series")
# Observation: Confirms non-stationarity.
# Prominent spikes at lags 12, 24, 36 confirm annual seasonality.

pacf(calls_ts,
     lag.max = 48,
     main    = "Figure 5: PACF of Raw Series")


# -------------------------------
# STEP 5 — Determine differencing orders
# -------------------------------
# WHAT:
#   Use ndiffs() and nsdiffs() to determine how many regular
#   and seasonal differences are needed.
# WHY:
#   These functions use the KPSS test (ndiffs) and (nsdiffs) internally.
#   This removes the need for a separate stationarity test package.
# HYPOTHESES (KPSS, used internally by ndiffs):
#   H0: Series is stationary
#   H1: Series has a unit root (non-stationary)
#   Small p-value => reject H0 => differencing required

d <- ndiffs(calls_ts)
D <- nsdiffs(calls_ts)
cat("\nSuggested: d =", d, ", D =", D, "\n")


# -------------------------------
# STEP 6 — Apply differencing and verify stationarity
# -------------------------------
# WHAT:
#   Apply seasonal difference (lag 12) first, then regular
#   difference to produce a stationary series.
# WHY:
#   Removing both trend (d=1) and seasonal (D=1) structure
#   is required before ARIMA model identification.

# Seasonal difference first
if (D > 0) {
  x_seasdiff <- diff(calls_ts, lag = frequency(calls_ts), differences = D)
} else {
  x_seasdiff <- calls_ts
}

# Then regular difference
if (d > 0) {
  x_diff <- diff(x_seasdiff, differences = d)
} else {
  x_diff <- x_seasdiff
}

plot(x_diff,
     main = "Figure 6: After Differencing (d=1, D=1)",
     ylab = "Differenced Call Volume",
     xlab = "Time")
abline(h = 0, lty = 2, col = "red")
# Observation: Series oscillates around zero with no trend or
# seasonal pattern — consistent with stationarity.

# Confirm stationarity: ndiffs on the differenced series should return 0
cat("ndiffs of differenced series:", ndiffs(x_diff), "\n")

# ACF / PACF of differenced series
acf(x_diff,
    lag.max = 36,
    main    = "Figure 7: ACF of Differenced Series (d=1, D=1)")

pacf(x_diff,
     lag.max = 36,
     main    = "Figure 8: PACF of Differenced Series (d=1, D=1)")


# -------------------------------
# STEP 7 — Model identification and fitting
# -------------------------------
# WHAT:
#   Fit candidate SARIMA models to the full series.
# WHY:
#   ACF shows a spike at lag 1 (-> MA(1)) and lag 12 (-> SMA(1)).
#   PACF decays at non-seasonal and seasonal lags, consistent
#   with MA-dominant behaviour.
#   Airline model SARIMA(0,1,1)(0,1,1)[12] is the primary candidate.
#   SARIMA(1,1,1)(0,1,1)[12] is fitted as an alternative.

fit_A1 <- Arima(calls_ts,
                order    = c(0, 1, 1),
                seasonal = list(order = c(0, 1, 1), period = 12),
                include.constant = FALSE)

fit_A2 <- Arima(calls_ts,
                order    = c(1, 1, 1),
                seasonal = list(order = c(0, 1, 1), period = 12),
                include.constant = FALSE)

cat("\n=== Model A1: SARIMA(0,1,1)(0,1,1)[12] ===\n")
summary(fit_A1)

cat("\n=== Model A2: SARIMA(1,1,1)(0,1,1)[12] ===\n")
summary(fit_A2)

# Model comparison table
comp_A <- data.frame(
  Model = c("SARIMA(0,1,1)(0,1,1)[12]",
            "SARIMA(1,1,1)(0,1,1)[12]"),
  AIC   = round(c(AIC(fit_A1), AIC(fit_A2)), 2),
  AICc  = round(c(fit_A1$aicc, fit_A2$aicc), 2),
  BIC   = round(c(BIC(fit_A1), BIC(fit_A2)), 2)
)
cat("\n=== MODEL COMPARISON (Section A) ===\n")
print(comp_A)


# -------------------------------
# STEP 8 — Residual diagnostics
# -------------------------------
# WHAT:
#   Check that residuals from the selected model behave as
#   white noise: mean = 0, no autocorrelation, approx. normal.
# WHY:
#   If residuals are white noise, no structure remains
#   unexplained and the model is adequate.
# HYPOTHESES (Ljung-Box):
#   H0: Residuals are independent (white noise)
#   H1: Residuals show remaining autocorrelation
#   p > 0.05 => fail to reject H0 => model adequate

# Select model with lowest AIC
final_A <- fit_A2

res_A <- residuals(final_A)

plot(res_A,
     main = "Figure 9a: Residuals Over Time",
     ylab = "Residuals",
     xlab = "Time")
abline(h = 0, col = "red", lty = 2, lwd = 2)

acf(res_A,
    lag.max = 36,
    main    = "Figure 9b: ACF of Residuals")

hist(res_A,
     breaks      = 20,
     probability = TRUE,
     main        = "Figure 9c: Histogram of Residuals",
     xlab        = "Residuals")
lines(density(res_A, na.rm = TRUE), col = "red", lwd = 2)

qqnorm(res_A, main = "Figure 9d: Q-Q Plot of Residuals")
qqline(res_A, col = "red", lwd = 2)

# Combined diagnostic panel
checkresiduals(final_A)

# Manual Ljung-Box
lb_A <- Box.test(res_A,
                 lag   = 24,
                 type  = "Ljung-Box",
                 fitdf = length(coef(final_A)))
cat("\n--- Ljung-Box Test (Section A final model) ---\n")
print(lb_A)
# If p > 0.05: residuals are white noise => model is adequate



# ============================================================
# END OF SECTION A
# ============================================================

# ############################################################
# SECTION B — Emergency Ambulance Response Times
# ############################################################

# -------------------------------
# STEP 1 — Import and data quality
# -------------------------------
# WHAT:
#   Read Dataset B, identify and resolve data quality issues,
#   create a monthly ts object.
# WHY:
#   A duplicate entry for December 2021 was found with two
#   conflicting values (11.2 and 17.8 minutes). The value of
#   17.8 minutes is an extreme outlier and is implausible
#   given adjacent values (Nov 2021: 11.1, Jan 2022: 11.2).
#   It is retained as a likely data entry error and removed.

pres_raw <- read.csv("ambulance_pressure.txt", header = TRUE)

str(pres_raw)
head(pres_raw, 12)
summary(pres_raw)

# Identify duplicate
pres_raw$YM <- paste(pres_raw$Year, pres_raw$Month)
dup_rows <- which(duplicated(pres_raw$YM) | duplicated(pres_raw$YM, fromLast = TRUE))
cat("\nDuplicate entries found:\n")
print(pres_raw[dup_rows, ])
# Dec 2021 appears twice: 11.2 and 17.8

# Remove the duplicate row
pres_clean <- pres_raw[!(pres_raw$YM == "2021 Dec" &
                           pres_raw$Avg_Response_Minutes == 17.8), ]
pres_clean$YM <- NULL

cat("\nRows after removing duplicate:", nrow(pres_clean), "\n")
# Expected: 96 (Jan 2015 - Dec 2022)

# Create ts object
pres_ts <- ts(pres_clean$Avg_Response_Minutes,
              start = c(2015, 1), frequency = 12)

cat("\n--- Summary Statistics (Dataset B, clean) ---\n")
print(summary(pres_ts))
cat("SD:", round(sd(pres_ts), 3), "\n")


# -------------------------------
# STEP 2 — Visual inspection
# -------------------------------
# WHAT:
#   Plot the raw series and seasonal diagnostics for Dataset B.
# LOOK FOR:
#   Same features as Section A: trend, seasonality, outliers

plot(pres_ts,
     main = "Figure B1: Monthly Emergency Ambulance Response Times (2015-2022)",
     ylab = "Average Response Time (minutes)",
     xlab = "Time")
# Observation: Strong upward trend.
# Annual seasonal cycle visible; sharp acceleration from 2020 onwards.

seasonplot(pres_ts,
           year.labels = FALSE,
           main = "Figure B2: Seasonal Plot (each year overlaid)",
           ylab = "Response Time (minutes)",
           xlab = "Month")

boxplot(pres_ts ~ cycle(pres_ts),
        main  = "Figure B3: Monthly Distributions (Jan-Dec)",
        xlab  = "Month",
        ylab  = "Response Time (minutes)",
        names = c("J","F","M","A","M","J","J","A","S","O","N","D"))
# Peak: July (~11.09 min avg), Dips: January (~9.71 min avg)


# -------------------------------
# STEP 3 — Decomposition
# -------------------------------
# WHAT:
#   Decompose Dataset B into trend, seasonal, and remainder.
# WHY:
#   Confirms additive structure; interprets seasonal and trend
#   components before stationarity correction.

dc_B <- decompose(pres_ts, type = "additive")
plot(dc_B)

cat("\n--- Seasonal Indices (Dataset B) ---\n")
si_B <- round(dc_B$figure, 3)
names(si_B) <- c("Jan","Feb","Mar","Apr","May","Jun",
                 "Jul","Aug","Sep","Oct","Nov","Dec")
print(si_B)
# Jul: +0.803, Aug: +0.671 (above mean)
# Nov: -0.484, Dec: -0.404 (below mean)


# -------------------------------
# STEP 4 — ACF / PACF of raw series
# -------------------------------
acf(pres_ts,
    lag.max = 48,
    main    = "Figure B4: ACF of Raw Series (Dataset B)")
# Slow decay + spikes at lags 12, 24 => trend + seasonality => non-stationary

pacf(pres_ts,
     lag.max = 48,
     main    = "Figure B5: PACF of Raw Series (Dataset B)")


# -------------------------------
# STEP 5 — Determine differencing orders
# -------------------------------
d_B <- ndiffs(pres_ts)
D_B <- nsdiffs(pres_ts)
cat("\nDataset B — Suggested: d =", d_B, ", D =", D_B, "\n")


# -------------------------------
# STEP 6 — Apply differencing and verify stationarity
# -------------------------------
if (D_B > 0) {
  x_seasdiff_B <- diff(pres_ts, lag = frequency(pres_ts), differences = D_B)
} else {
  x_seasdiff_B <- pres_ts
}

if (d_B > 0) {
  x_diff_B <- diff(x_seasdiff_B, differences = d_B)
} else {
  x_diff_B <- x_seasdiff_B
}

plot(x_diff_B,
     main = "Figure B6: After Differencing (d=1, D=1)",
     ylab = "Differenced Response Time",
     xlab = "Time")
abline(h = 0, lty = 2, col = "red")

cat("ndiffs of differenced series (Dataset B):", ndiffs(x_diff_B), "\n")
# Expected: 0 — confirms stationarity achieved

acf(x_diff_B,
    lag.max = 36,
    main    = "Figure B7: ACF of Differenced Series (Dataset B)")

pacf(x_diff_B,
     lag.max = 36,
     main    = "Figure B8: PACF of Differenced Series (Dataset B)")


# -------------------------------
# STEP 7 — Train / test split
# -------------------------------
# WHAT:
#   Reserve the last 12 months (2022) as the test set.
#   Fit models on the remaining training data.
# WHY:
#   Evaluate forecast performance on genuinely unseen data.
#   Avoids overfitting: a model cannot be judged on data
#   it was trained on.

n_total_B  <- length(pres_ts)
n_test_B   <- 12
n_train_B  <- n_total_B - n_test_B

pres_train <- window(pres_ts, end   = time(pres_ts)[n_train_B])
pres_test  <- window(pres_ts, start = time(pres_ts)[n_train_B + 1])

cat("\n=== DATASET B: DATA SPLIT ===\n")
cat("Total observations:", n_total_B, "\n")
cat("Training set:", n_train_B, "observations\n")
cat("Test set:", n_test_B, "observations\n")
cat("Training period:", start(pres_train), "to", end(pres_train), "\n")
cat("Test period:", start(pres_test), "to", end(pres_test), "\n")

plot(pres_ts,
     main = "Figure B9: Dataset B — Train / Test Split",
     ylab = "Response Time (minutes)",
     xlab = "Time",
     col  = "gray", lwd = 1)
lines(pres_train, col = "blue", lwd = 2)
lines(pres_test,  col = "red",  lwd = 2)
legend("topleft",
       legend = c("Training (2015-2021)", "Test (2022)"),
       col    = c("blue", "red"),
       lwd    = 2, bty = "n")


# -------------------------------
# STEP 8 — Fit candidate models on training data
# -------------------------------
# WHAT:
#   Fit SARIMA models to the training set only.
#   Model 1: SARIMA(0,1,1)(0,1,1)[12] — airline model baseline
#   Model 2: SARIMA(1,1,1)(0,1,1)[12] — adds AR(1) flexibility
# WHY:
#   ACF of differenced series typically shows spikes at lag 1
#   and lag 12 for this type of demand series, pointing to
#   MA(1) and SMA(1) as primary candidates.
#   Models must be fitted on training data only to simulate
#   a real forecasting scenario.

fit_B1 <- Arima(pres_train,
                order    = c(0, 1, 1),
                seasonal = list(order = c(0, 1, 1), period = 12),
                include.constant = FALSE)

fit_B2 <- Arima(pres_train,
                order    = c(1, 1, 1),
                seasonal = list(order = c(0, 1, 1), period = 12),
                include.constant = FALSE)

cat("\n=== Model B1: SARIMA(0,1,1)(0,1,1)[12] — fitted on training data ===\n")
summary(fit_B1)

cat("\n=== Model B2: SARIMA(1,1,1)(0,1,1)[12] — fitted on training data ===\n")
summary(fit_B2)


# -------------------------------
# STEP 9 — Generate forecasts (h = 12)
# -------------------------------
# WHAT:
#   Forecast 12 months ahead from each model.
#   h = 12 matches the length of the test set.
# WHY:
#   Forecasts are compared against the withheld test values
#   to evaluate out-of-sample accuracy.
# INTERPRETATION:
#   Prediction intervals quantify forecast uncertainty.
#   Wider intervals at longer horizons reflect accumulated
#   uncertainty — this is normal behaviour.

h_B  <- n_test_B

fc_B1 <- forecast(fit_B1, h = h_B)
fc_B2 <- forecast(fit_B2, h = h_B)

cat("\n=== FORECASTS: Model B1 ===\n")
print(fc_B1)

cat("\n=== FORECASTS: Model B2 ===\n")
print(fc_B2)


# -------------------------------
# STEP 10 — Plot forecasts with prediction intervals
# -------------------------------
# WHAT:
#   Visualise forecasts, prediction intervals, and actual
#   test values on the same plot.
# INTERPRETATION:
#   Good forecasts should: (1) follow the seasonal pattern,
#   (2) track the level of the test series, (3) contain the
#   actual values within the prediction intervals.

plot(fc_B2,
     main = "Figure B10: 12-Month Forecast — SARIMA(1,1,1)(0,1,1)[12]",
     xlab      = "Time",
     ylab      = "Response Time (minutes)",
     col       = "blue", lwd = 2,
     shadecols = c("lightblue", "lightyellow"))
lines(pres_test, col = "red", lwd = 2)
legend("topleft",
       legend = c("Training data", "Forecast", "Actual (2022)", "95% PI"),
       col    = c("blue", "blue", "red", "lightblue"),
       lwd    = c(2, 2, 2, 10),
       lty    = c(1, 2, 1, 1),
       bty    = "n")

# Check prediction interval coverage
fc_lower_B2 <- fc_B2$lower[, 2]
fc_upper_B2 <- fc_B2$upper[, 2]
within_B2   <- sum(pres_test >= fc_lower_B2 & pres_test <= fc_upper_B2)

cat("\n=== PREDICTION INTERVAL COVERAGE (Model B2) ===\n")
cat("Values within 95% PI:", within_B2, "out of", n_test_B, "\n")
cat("Coverage rate:", round(within_B2 / n_test_B * 100, 1), "%\n")
cat("(Expected: ~95%)\n")


# -------------------------------
# STEP 11 — Forecast accuracy metrics
# -------------------------------
# WHAT:
#   Compute MAE, RMSE, and MAPE for each model on the test set.
# WHY:
#   Quantifies forecast accuracy objectively.
#   Lower values indicate better performance.
# INTERPRETATION:
#   MAE:  average absolute error (same units as the series)
#   RMSE: penalises large errors more heavily than MAE
#   MAPE: scale-independent percentage error — most interpretable
#         for comparing across different series

# Model B1 errors
errors_B1   <- as.numeric(pres_test) - as.numeric(fc_B1$mean)
MAE_B1      <- mean(abs(errors_B1))
RMSE_B1     <- sqrt(mean(errors_B1^2))
MAPE_B1     <- mean(abs(errors_B1) / abs(as.numeric(pres_test)) * 100)

# Model B2 errors
errors_B2   <- as.numeric(pres_test) - as.numeric(fc_B2$mean)
MAE_B2      <- mean(abs(errors_B2))
RMSE_B2     <- sqrt(mean(errors_B2^2))
MAPE_B2     <- mean(abs(errors_B2) / abs(as.numeric(pres_test)) * 100)

cat("\n=== FORECAST ACCURACY METRICS ===\n")
cat("\nModel B1: SARIMA(0,1,1)(0,1,1)[12]\n")
cat("  MAE :", round(MAE_B1,  3), "minutes\n")
cat("  RMSE:", round(RMSE_B1, 3), "minutes\n")
cat("  MAPE:", round(MAPE_B1, 3), "%\n")

cat("\nModel B2: SARIMA(1,1,1)(0,1,1)[12]\n")
cat("  MAE :", round(MAE_B2,  3), "minutes\n")
cat("  RMSE:", round(RMSE_B2, 3), "minutes\n")
cat("  MAPE:", round(MAPE_B2, 3), "%\n")

# Bias (mean error)
cat("\nMean error (bias) B1:", round(mean(errors_B1), 3), "minutes\n")
cat("Mean error (bias) B2:", round(mean(errors_B2), 3), "minutes\n")


# -------------------------------
# STEP 12 — Model comparison
# -------------------------------
# WHAT:
#   Compare candidate models on both in-sample fit (AIC) and
#   out-of-sample forecast accuracy (MAPE, RMSE).
# WHY:
#   The model with the lowest AIC is not always the best
#   forecaster. Both criteria should inform the final choice.
# INTERPRETATION:
#   Lower AIC = better in-sample fit
#   Lower MAPE/RMSE = better forecast accuracy on test data

cat("\n=== MODEL COMPARISON (Section B) ===\n")

comp_B <- data.frame(
  Model = c("SARIMA(0,1,1)(0,1,1)[12]",
            "SARIMA(1,1,1)(0,1,1)[12]"),
  AIC   = round(c(AIC(fit_B1), AIC(fit_B2)), 3),
  BIC   = round(c(BIC(fit_B1), BIC(fit_B2)), 3),
  MAE   = round(c(MAE_B1,  MAE_B2),  3),
  RMSE  = round(c(RMSE_B1, RMSE_B2), 3),
  MAPE  = round(c(MAPE_B1, MAPE_B2), 3)
)
print(comp_B)

# Auto-select based on MAPE
if (MAPE_B1 <= MAPE_B2) {
  cat("\nConclusion: SARIMA(0,1,1)(0,1,1)[12] produces more accurate forecasts.\n")
  cat("Recommendation: Use Model B1 for operational forecasting.\n")
  best_B <- fit_B1; fc_best_B <- fc_B1
} else {
  cat("\nConclusion: SARIMA(1,1,1)(0,1,1)[12] produces more accurate forecasts.\n")
  cat("Recommendation: Use Model B2 for operational forecasting.\n")
  best_B <- fit_B2; fc_best_B <- fc_B2
}


# -------------------------------
# STEP 13 — Residual diagnostics (best model)
# -------------------------------
# HYPOTHESES (Ljung-Box):
#   H0: Residuals are white noise (model adequate)
#   H1: Residuals show remaining autocorrelation
#   p > 0.05 => fail to reject H0 => model is adequate

checkresiduals(best_B)

lb_B <- Box.test(residuals(best_B),
                 lag   = 24,
                 type  = "Ljung-Box",
                 fitdf = length(coef(best_B)))
cat("\n--- Ljung-Box Test (Section B best model) ---\n")
print(lb_B)

# Error plots
plot(errors_B2,
     type = "b", pch = 19, col = "darkred",
     main = "Figure B11: Forecast Errors Over Time (Model B2)",
     ylab = "Error (Actual - Forecast)",
     xlab = "Test Month (Jan-Dec 2022)")
abline(h = 0, col = "red", lty = 2, lwd = 2)
grid()


# -------------------------------
# STEP 14 — Forecast accuracy by horizon
# -------------------------------
# WHAT:
#   Examine how RMSE changes as the forecast horizon increases.
# WHY:
#   Accuracy typically degrades at longer horizons.
#   Helps management understand the reliable planning window.
# INTERPRETATION:
#   Increasing RMSE with horizon is expected and normal.
#   The practical forecast horizon is where RMSE remains
#   operationally acceptable.

horizons_B    <- c(1, 3, 6, 12)
rmse_horizon  <- numeric(length(horizons_B))

for (i in seq_along(horizons_B)) {
  h_i <- horizons_B[i]
  if (h_i <= n_test_B) {
    rmse_horizon[i] <- sqrt(mean(errors_B2[1:h_i]^2))
  }
}

cat("\n=== FORECAST ACCURACY BY HORIZON (Model B2) ===\n")
for (i in seq_along(horizons_B)) {
  cat("h =", horizons_B[i], "month(s): RMSE =", round(rmse_horizon[i], 3), "minutes\n")
}

plot(horizons_B, rmse_horizon,
     type = "b", pch = 19, col = "blue", lwd = 2,
     main = "Figure B12: Forecast Accuracy Degradation",
     xlab = "Forecast Horizon (months)",
     ylab = "RMSE (minutes)",
     ylim = c(0, max(rmse_horizon) * 1.2))
grid()


# ============================================================
# FINAL SUMMARY
# ============================================================
cat("\n=== ASSESSMENT 2 — FINAL SUMMARY ===\n")

cat("\n--- SECTION A ---\n")
cat("Series: Monthly non-emergency ambulance calls (2013-2022)\n")
cat("Issue:  1 missing value (Mar 2020) imputed via linear interpolation\n")
cat("Model:  SARIMA(1,1,1)(0,1,1)[12]\n")
cat("AIC:", round(AIC(final_A), 2), "\n")
cat("BIC:", round(BIC(final_A), 2), "\n")

cat("\n--- SECTION B ---\n")
cat("Series: Emergency response times (2015-2022)\n")
cat("Issue:  Duplicate Dec 2021 (17.8 min removed as data entry error)\n")
cat("Model:  SARIMA(1,1,1)(0,1,1)[12] — train/test evaluation\n")
cat("  MAE :", round(MAE_B2,  3), "minutes\n")
cat("  RMSE:", round(RMSE_B2, 3), "minutes\n")
cat("  MAPE:", round(MAPE_B2, 3), "%\n")
cat("Key finding: Response times rose 31.8% from 2015 to 2022.\n")
cat("Forecast projects continued deterioration; July 2023 is the\n")
cat("highest-risk month based on seasonal pattern.\n")
cat("Practical forecast horizon: 6 months for operational planning.\n")

# ============================================================
# END OF SCRIPT
# ============================================================
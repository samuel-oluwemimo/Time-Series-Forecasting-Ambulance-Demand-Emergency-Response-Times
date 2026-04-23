# ==============================================================================
# MS4S09: Data Mining and Statistical Modelling - Assessment 2
# SECTION A: Time Series Modelling of Dataset A (Ambulance Calls)
# ==============================================================================

# ------------------------------------------------------------------------------
# STEP 0: Setup and Libraries
# ------------------------------------------------------------------------------
library(forecast)

# ------------------------------------------------------------------------------
# TASK A1: Data Import, Cleaning, and Preparation
# ------------------------------------------------------------------------------

# 1.1 Import Data
data_A <- read.csv('ambulance_calls.txt', stringsAsFactors = FALSE)
data_B <- read.csv('ambulance_pressure.txt', stringsAsFactors = FALSE)

# 1.2 Convert to Time Series Object
# Mapping month abbreviations to numbers
data_A$MonthNum <- match(data_A$Month, month.abb)
calls_ts <- ts(data_A$Calls, 
               start = c(data_A$Year[1], data_A$MonthNum[1]), 
               frequency = 12)

# Raw Time Series Plot
plot(calls_ts, 
     main = "Figure 1: Raw Monthly Non-Emergency Ambulance Calls (2013-2022)", 
     xlab = "Year", ylab = "Call Volume", lwd = 2)

# 1.3 Missing Value Identification & Imputation
# Identifying the structural gap (NA) observed in early 2020 (March)
missing_indices <- which(is.na(calls_ts))
cat("Missing data found at index:", missing_indices, "\n")

calls_ts <- approx(x = seq_along(calls_ts), 
                   y = calls_ts, 
                   xout = seq_along(calls_ts))$y

# Converting back to time series after cleaning
calls_ts <- ts(calls_ts, 
               start = c(data_A$Year[1], data_A$MonthNum[1]), 
               frequency = 12)

# ------------------------------------------------------------------------------
# TASK A2: Exploratory Data Analysis (EDA)
# ------------------------------------------------------------------------------

# 2.1 Clean Time Series Plot
plot(calls_ts, 
     main = "Figure 2: Monthly Non-Emergency Ambulance Calls (2013-2022)", 
     xlab = "Year", ylab = "Call Volume", lwd = 2)

# 2.2 Seasonal Analysis (Overlaid Annual Cycles)
seasonplot(calls_ts, year.labels = TRUE, 
           main = "Figure 3: Seasonal Plot (Annual Cycles)",
           ylab = "Calls", col = rainbow(10))

# 2.3 Variance and Median Distribution
boxplot(calls_ts ~ cycle(calls_ts), 
        main = "Figure 4: Monthly Distribution and Outlier Check",
        names = month.abb, xlab = "Month", ylab = "Calls", col = "lightblue")

# OBSERVATION: 
# Trend: Clear upward linear trend.
# Seasonality: Strong annual cycles; peaks in July, dips in Dec/Feb.
# Variance: seasonal magnitude does not increase with the trend level (Additive 
# behavior).

# ------------------------------------------------------------------------------
# TASK A3: Time Series Decomposition
# ------------------------------------------------------------------------------

# 3.1 Applying Additive Decomposition
dc_calls <- decompose(calls_ts, type = "additive")
plot(dc_calls)

# 3.2 Create anomaly series (residuals from linear trend)
# We remove Trend and Seasonality to isolate the residuals
calls_anom <- na.omit(dc_calls$random)

# ------------------------------------------------------------------------------
# TASK A4: Stationarity Assessment
# ------------------------------------------------------------------------------

# 4.1 Visual Inspection of Residuals
plot(calls_anom, main = "Figure 5: Detrended/Deseasonalized Anomalies",
     ylab = "Residual Value", xlab = "Time")
abline(h = 0, col = "red", lty = 2)

# 4.2 ACF/PACF Analysis
# Used to verify stationarity and identify AR/MA orders
acf(calls_anom, main = "ACF: Anomaly Series")
pacf(calls_anom, main = "PACF: Anomaly Series")

# ------------------------------------------------------------------------------
# TASK A5: Stochastic Modelling & Model Selection
# ------------------------------------------------------------------------------

# 5.1 Fitting Candidate Models
# We compare AR(1), MA(1), and ARMA(1,1) based on ACF/PACF signatures
fit_ar1    <- arima(calls_anom, order = c(1, 0, 0))
fit_ma1    <- arima(calls_anom, order = c(0, 0, 1))
fit_arma11 <- arima(calls_anom, order = c(1, 0, 1))

# 5.2 Model Selection via Information Criteria (AIC/BIC)
comparison_table <- data.frame(
  Model = c("AR(1)", "MA(1)", "ARMA(1,1)"),
  AIC   = c(AIC(fit_ar1), AIC(fit_ma1), AIC(fit_arma)),
  BIC   = c(BIC(fit_ar1), BIC(fit_ma1), BIC(fit_arma))
)

print("--- Model Comparison Table ---")
print(comparison_table)
# -------------------------------
# OUTPUT DISCUSSION (AIC/BIC table) — using results
# -------------------------------
# Your comparison:
#   AR(1)      AIC = 976.0369   BIC = 984.0833
#   MA(1)      AIC = 977.7350  BIC = 985.7814
#   ARMA(1,1)  AIC = 8413.8908   BIC = 8435.5394
#
# Interpretation:
# - Lower AIC/BIC is preferred.
# - AR(1) is best by both AIC and BIC.
# - Now we check residuals to confirm adequacy.

# Logic: Automatically select the best model
best_model_name <- comparison_table$Model[which.min(comparison_table$AIC)]
cat("Selected Model based on lowest AIC:", best_model_name, "\n")


# 5.3 Diagnostic Checking
final_fit <- fit_ar1
res <- residuals(final_fit)

# Residual time plot
plot(res,
     main = "STEP 11a: Residuals over time (final model)",
     ylab = "Residuals", xlab = "Time")
abline(h = 0, col = "red", lwd = 2)

# Residual ACF (should show no significant structure)
acf(res, lag.max = 60, main = "STEP 11b: ACF of residuals")

# Histogram + density (rough normality check)
hist(res, breaks = 20, probability = TRUE,
     main = "STEP 11c: Histogram of residuals",
     xlab = "Residuals")
lines(density(res, na.rm = TRUE), col = "red", lwd = 2)

# Q–Q plot (rough normality check)
qqnorm(res, main = "STEP 11d: Q–Q plot of residuals")
qqline(res, col = "red", lwd = 2)


# Checking if residuals are White Noise 
checkresiduals(fit_ar1)

# Ljung-Box Test: H0 = Residuals are independent (White Noise)
lb <- Box.test(res,
               lag = 12,
               type = "Ljung-Box")
print(lb)
# ==============================================================================
# SECTION B: Professional Report Analysis (Dataset B)
# ==============================================================================



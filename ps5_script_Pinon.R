# Part 1: Setup, Loading Libraries

library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)


# Part 2: Penalized Regression

# 2.1 The Data

# 2.1a.

fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>     # next month's change in the unemployment rate
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()   # predictors: all series this month
y <- fm_u$y_next                                     # target: next month's change

train <- fm_u$date < as.Date("1979-12-01")                                     # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01") # 1980-1989

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]


# 2.1b.

mean(y_train)

mean(y_val)

# Both of these means are very close to zero, which tells us that on average, the level of the unemployment rate over each sample is roughly constant.


# 2.2 Choose Lambda on a Validation Sample

grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)

# The lasso method chooses a lambda value of 0.0126. The ridge method chooses a lambda value of 0.2868. 

# The validation RMSE is significantly higher when lambda is 0, and when it is 1. For the former, the weak penalty pushes both methods to the OLS estimates. For the latter, the strong penalty pushes both estimates to zero.


# 2.3. Which Variables Does the Lasso Select?

first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)

# The lasso keeps 19 of the original 121 series.

# The five series with the largest parameters in absolute value are USTPU, NDMANEMP, IPMAT, HOUSTW, and CUSR0000SAS.

# These series represent the following indicators, respectively: "All Employees: Trade, Transportation & Utilities", "All Employees: Nondurable goods", "IP: Materials", "Housing Starts, West", and "CPI: Services".

# The coefficients on the first four indicators are negative, which makes sense: as they increase, the change in unemployment is negative. As the CPI of services increases, as does the unemployment rate, which is why the coeffecient on the final estimator is positive.

# UNRATE is not among these estimators.


# 2.4 The Horse Race

origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]           # this month's change in unemployment, for the AR(1)

e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)               # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results


# 2.4a.

# There are three forecasts in this horse race, with the lasso model forecasting best. Its RMSE of 0.136 is a reduction by 10.53% from the AR(1) model, which had an RMSE of 0.152.


# 2.4b. 

forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)

# The p-value of the test is 0.0002, which is very low and confirms that the two forecasts are not equal in accuracy. The DM stat is positive, confirming that the lasso model is more accurate than the AR(1) model.


# 2.4c.

plot_df <- data.frame(
  date   = fm_u$date[origins],
  n_kept = n_kept
)

ggplot(plot_df, aes(date, n_kept)) +
  geom_step() +
  labs(title = "Predictors retained by lasso at each forecast origin",
       x = "Forecast origin date", y = "Number of nonzero coefficients")

# The number of series kept by the lasso model varies between roughly 15 and 24 within the observed dates, showing tha the lasso's choice of predictors is not very stable.


# 2.5 Sparse vs Dense: Housing Starts

penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>            # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

penalized_race("UNRATE")    # should match your results in 2.4
penalized_race("HOUST")

# For housing starts, the RMSE of ridge is 0.102, and the RMSE for lasso is 0.0761.

# Since lasso is ideal for sparse problems like housing starts, where only a few predictors matter, it's penalty on the sum of the absolute value of the parameters produces a more accurate forecast. The ridge model penalizes the sum of the squared parameters, making it better suited for a dense problem with lots of relevant parameters.


# Part 3: Trees, Forests, and Boosting: Peak Electricity Demand

# 3.1 The Data

# 3.1a.

elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3,          # peak half-hourly demand (GW)
            Temp = max(Temperature),           # daily max temperature (C)
            Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE),       # day of the week
         Lag1 = lag(Peak, 1),                  # yesterday's peak
         Lag7 = lag(Peak, 7),                  # peak one week ago
         TempLag1 = lag(Temp, 1)) |>           # yesterday's max temperature
  filter(!is.na(Lag7)) |>
  as_tibble()

# 3.1b.

ggplot(elec, aes(Temp, Peak)) +
  geom_point() +
  labs(title = "Peak Half-Hourly Demand Over Daily Max Temperature",
       x = "Daily Max Temperature", y = "Peak Half-Hourly Electricity Demand")

# The relationship is negative from Temp = 10 to Temp = 20, and positive from Temp = 20 onward.

# This shape makes sense with the understanding of 20 degrees Celsius being a reasonably comfortable temperature. If the temperature is lower, then people are using electricity for heating, and if it's higher, people will be using electricity for cooling.


# 3.2 Tune Boosting on a Validation Sample

features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")

fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)

xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]

# This code tries 12 different combinations of tuning parameters, and chooses the first one as the most accurate. There does not appear to be any real correlation between tree depth and accuracy, except that the two most accurate trees are very shallow.


# 3.3 The Horse Race

test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]

elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}

elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}
elec_accuracy(elec_fc)

# 3.3a.

# The boosting model is the most accurate, with quadratic and forest tied for second, followed by linear, and finally srw.


# 3.3b.

max(elec$Peak[year(elec$Date) <= 2013])
elec_fc |> filter(Actual > max(elec$Peak[year(elec$Date) <= 2013]))

# For these five dates in 2014 when the peak was higher than the 2012-13 peak, the forest and boosting forecasts are always lower than the quadratic forecast.

# Trees predict the average of the training observations that land in a leaf, and the forest forecast, and the forest averages those trees, confining the forecast to plateau at the most recent training sample.

# The quadratic forecast does not face this limitation, so it can keep climbing past the forest and the boosting forecasts, resulting in higher and sometimes more accurate forecasts.


# 3.4 Feature Engineering: Yesterday's Temperature

features2 <- c(features, "TempLag1")       # add yesterday's temperature

elec_fc2 <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) +
                  Lag1 + Lag7, data = train)
  m_xgb2 <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds,
                    max_depth = best$depth, learning_rate = best$eta,
                    nthreads = 1, seed = 422)
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag = predict(m_xgb2, test[features2])))
}
elec_accuracy(elec_fc2)

# The new feature reduced the quadratic RMSE from 0.337 to 0.272, a 19.3% improvement.

# It also reduced the boosting RMSE from 0.318 to 0.300, a 5.7% improvement.

# The boosting model had previously beat out the quadratic, but now with the new feature, the quadratic model is the more accurate one.

# It's clear here that building a good feature did much more to reduce RMSE and improve accuracy than choosing a more complicated model did.


# Part 4: Forecasting Recessions at Short and Long Horizons

# 4.1 The Data

ids <- c("USREC", "GS10", "TB3MS", "UNRATE")
rec_raw <- map(ids, \(id) fredr(series_id = id) |>
                 select(date, value) |>
                 rename(!!id := value)) |>
  reduce(inner_join, by = "date")
write_csv(rec_raw, "data/recession_data.csv")

rec_raw <- read_csv("data/recession_data.csv", show_col_types = FALSE)


# 4.2 The Horse Race at Horizon h

rec_race <- function(h) {
  d <- rec_raw |>
    mutate(term = GS10 - TB3MS,                    # term spread
           dunemp = UNRATE - lag(UNRATE, 3),       # 3-month change in unemployment
           rec_h = lead(USREC, h)) |>              # recession h months later
    filter(date >= as.Date("1954-01-01"),
           date <= as.Date("2024-12-01") - months(h))
  first <- which(d$date == as.Date("1979-12-01"))
  out <- NULL
  for (o in first:nrow(d)) {
    train <- d[1:(o - h), ]                        # outcomes known by month o
    m_term <- glm(rec_h ~ term, family = binomial, data = train)
    m_unemp <- glm(rec_h ~ dunemp, family = binomial, data = train)
    m_both <- glm(rec_h ~ term + dunemp, family = binomial, data = train)
    m_rf <- ranger(factor(rec_h) ~ term + dunemp, data = train,
                   probability = TRUE, num.trees = 500)
    out <- bind_rows(out, tibble(
      origin = d$date[o],
      target = d$date[o] + months(h),
      y = d$rec_h[o],
      bench = mean(train$rec_h),
      logit_term = predict(m_term, d[o, ], type = "response"),
      logit_unemp = predict(m_unemp, d[o, ], type = "response"),
      logit_both = predict(m_both, d[o, ], type = "response"),
      forest = predict(m_rf, d[o, ])$predictions[, "1"]))
  }
  out
}

set.seed(422)
rec_fc_3 <- rec_race(3)
set.seed(422)
rec_fc_12 <- rec_race(12)
saveRDS(rec_fc_3, "results/rec_fc_3.rds")
saveRDS(rec_fc_12, "results/rec_fc_12.rds")


# 4.3 Brier Scores and AUC

score <- function(fc) {
  fc |>
    pivot_longer(bench:forest, names_to = "Model", values_to = "p") |>
    group_by(Model) |>
    summarise(Brier = mean((y - p)^2),
              AUC = as.numeric(auc(y, p, quiet = TRUE)))
}
score(rec_fc_3)
score(rec_fc_12)

# 4.3a.

# At h = 3, the Brier logit_term predictor works best. At h = 12, the Brier logit_unemp predictor works best.

# The Brier logit_term predictor at h = 3 beats the Brier benchmark at both horizons.

# On a greater horizon of 12 months compared to 3, the logit with unemployment change has more months of unemployment data to work with, offering a better forecast than it could on the 3 month horizon.


# 4.3b.

# The random forest loses to logit_both and logit_unemp in the first test, and loses to logit_both and logit_term in the second.


# 4.4 A Closer Look at the Short Horizon

# 4.4a.

rec_fc_3 |>
  ggplot(aes(target)) +
  geom_area(aes(y = y), fill = "grey85") +
  geom_line(aes(y = logit_unemp), color = "#D55E00") +
  labs(title = "Probability of Recession in Three Months, Logit with Unemployment Change",
       x = "Month being forecast", y = "Probability") +
  theme_minimal()

# Generally, the probability forecast of recession rises shortly after a recession has already occured. This makes it very difficult to actually see a recession coming using this forecast, without awareness of other relevant indicator variables.


# 4.4b.

roc_3 <- roc(rec_fc_3$y, rec_fc_3$logit_unemp, quiet = TRUE)
plot(roc_3, legacy.axes = TRUE)

rec_fc_3 |>
  mutate(bin = cut(logit_unemp, c(0, 0.1, 0.2, 0.4, 1))) |>
  group_by(bin) |>
  summarise(months = n(),
            avg_forecast = mean(logit_unemp),
            share_recession = mean(y))

# Generally the forecasts seem decently calibrated. They are too low in the third group, with avg_forecast = 0.278 and share_recession = 0.447. In all other groups, they are too high.


# 4.4c.

rec_fc_3 |>
  summarise(TPR = mean(logit_unemp[y == 1] > 0.25),
            FPR = mean(logit_unemp[y == 0] > 0.25))

# 49.1% of the time that a recession is predicted, a recession occurs. 5.82% of the time that a recession does not occur, a recession was predicted.

# If missing a recession is much more costly than a false alarm, then the threshold should be lower than its current 25% level. It would be much better to be too generous in the prediction than let one slip by unanticipated. 


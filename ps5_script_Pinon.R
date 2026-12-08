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

# The validation RMSE is significntly higher when lambda is 0, and when it is 1. For the former, the weak penalty pushes both methods to the OLS estimates. For the latter, the strong penalty pushes both estimates to zero.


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











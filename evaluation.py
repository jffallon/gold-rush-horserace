"""
evaluation.py - Scoring the forecasts: loss functions, ratios and (Step 5) the DM test.

Both races use this file, and so do the app and reproduce.py,
so everyone gets the same numbers.

MEAN race (OLS, AR(1)):  forecasts table has  actual = return,  forecast = return forecast
                         -> scoreboard(fc)                      (RMSE and MAE)
VOLATILITY race (GARCH): forecasts table has  actual = squared return (variance proxy),
                                              forecast = variance forecast
                         -> scoreboard(fc, losses=("RMSE", "QLIKE"))
                         -> dm_table(fc, pairs, loss="qlike")   (and loss="squared")

Run it directly to print the mean-race scoreboards from forecasts_h1.csv / forecasts_h5.csv:
    python3 evaluation.py
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------
# Step 4: loss functions and the scoreboard
# ---------------------------------------------------------------

def rmse(actual, forecast):
    """
    Root Mean Squared Error = sqrt( average of (actual - forecast)^2 )
    Squaring punishes BIG misses much more than small ones.
    Same units as the returns (%), so 1.08 means "typically off by about 1.08%".
    """
    errors = np.asarray(actual) - np.asarray(forecast)
    return float(np.sqrt(np.mean(errors ** 2)))


def mae(actual, forecast):
    """
    Mean Absolute Error = average of |actual - forecast|
    Every miss counts in proportion to its size, so big days matter less than in RMSE.
    """
    errors = np.asarray(actual) - np.asarray(forecast)
    return float(np.mean(np.abs(errors)))


def qlike(proxy, var_forecast):
    """
    QLIKE loss for VOLATILITY forecasts (the volatility race), averaged over days:
        QLIKE_t = proxy_t / f_t - log(proxy_t / f_t) - 1
    proxy = realised variance proxy (squared return), f = variance forecast (> 0).
    It is 0 for a perfect forecast and positive otherwise, so ratios make sense.
    It punishes UNDER-predicting variance more than over-predicting, and is robust
    to the noise in the squared-return proxy (Patton, 2011).

    Days with a return of exactly 0 (proxy = 0) make log(0) undefined, so they are
    skipped here (14 such days in the full 2015-2025 sample). For the DM test we use
    the equivalent form log(f) + proxy / f, which needs no skipping (see loss_series).
    """
    proxy = np.asarray(proxy, dtype=float)
    f = np.asarray(var_forecast, dtype=float)
    keep = proxy > 0
    ratio = proxy[keep] / f[keep]
    return float(np.mean(ratio - np.log(ratio) - 1))


LOSS_FUNCTIONS = {"RMSE": rmse, "MAE": mae, "QLIKE": qlike}


def scoreboard(fc, benchmark="Naive", losses=("RMSE", "MAE")):
    """
    Builds the scoreboard from a forecasts table (date | actual | model | forecast | horizon).

    losses: ("RMSE", "MAE") for the mean race (default),
            ("RMSE", "QLIKE") for the volatility race.

    Ratio = model's loss / benchmark's loss
        below 1  -> the model BEATS the benchmark
        above 1  -> the model LOSES to the benchmark
    "Beats benchmark?" is judged on the first loss listed.
    """
    rows = {}
    for model, group in fc.groupby("model"):
        rows[model] = {name: LOSS_FUNCTIONS[name](group["actual"], group["forecast"])
                       for name in losses}
    table = pd.DataFrame(rows).T

    for name in losses:
        table[f"{name} ratio"] = table[name] / table.loc[benchmark, name]
    main = losses[0]
    table["Beats benchmark?"] = np.where(table[f"{main} ratio"] < 1, "yes", "no")
    table.loc[benchmark, "Beats benchmark?"] = "(benchmark)"

    # Put the benchmark first, then the rest best-to-worst on the first loss
    order = [benchmark] + table.drop(benchmark).sort_values(main).index.tolist()
    return table.loc[order]


# ---------------------------------------------------------------
# Step 5: the Diebold-Mariano test
# ---------------------------------------------------------------

def loss_series(actual, forecast, loss="squared"):
    """
    The loss on each day:
        "squared"  -> (actual - forecast)^2       matches RMSE (either race)
        "absolute" -> |actual - forecast|         matches MAE  (mean race)
        "qlike"    -> log(f) + proxy / f          QLIKE (volatility race; actual = squared
                                                   return, forecast = variance forecast)
    The "qlike" form differs from the one in qlike() only by a term that does not depend
    on the forecast, so DM tests on it are identical - and it allows zero returns.
    """
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    if loss == "squared":
        return (actual - forecast) ** 2
    if loss == "absolute":
        return np.abs(actual - forecast)
    if loss == "qlike":
        return np.log(forecast) + actual / forecast
    raise ValueError('loss must be "squared", "absolute" or "qlike"')


def newey_west_variance(d, lags):
    """
    HAC (Newey-West) long-run variance of the series d.
    Plain variance assumes each day is independent. But loss differences can be
    autocorrelated (e.g. volatile weeks hurt every model for several days in a row),
    so we add the autocovariances up to `lags`, with weights that fall linearly
    (the Bartlett kernel: 1 - j / (lags + 1)).
    """
    d = d - d.mean()
    T = len(d)
    lrv = np.sum(d * d) / T                       # gamma_0: ordinary variance
    for j in range(1, lags + 1):
        gamma_j = np.sum(d[j:] * d[:-j]) / T      # autocovariance at lag j
        lrv += 2 * (1 - j / (lags + 1)) * gamma_j
    return lrv


def diebold_mariano(actual, f_model, f_bench, loss="squared", h=1, lags=None):
    """
    Diebold-Mariano test of equal predictive accuracy.

        d_t   = loss(model)_t - loss(benchmark)_t     (the loss differential)
        DM    = mean(d) / sqrt( LRV(d) / T )          (LRV = HAC long-run variance)

    H0: both forecasts are equally accurate (mean of d = 0). DM ~ N(0,1) under H0.
        DM < 0  -> the model has the SMALLER loss (it is better)
        DM > 0  -> the model has the LARGER loss (it is worse)
        p < 0.05 -> the difference is statistically significant at 5%

    lags: Newey-West truncation. Default = max(h - 1, floor(4 * (T/100)^(2/9))),
          a standard rule of thumb (h - 1 is the minimum for h-step forecasts).
    """
    from scipy.stats import norm

    d = loss_series(actual, f_model, loss) - loss_series(actual, f_bench, loss)
    T = len(d)
    if lags is None:
        lags = max(h - 1, int(np.floor(4 * (T / 100) ** (2 / 9))))

    dm = d.mean() / np.sqrt(newey_west_variance(d, lags) / T)
    p_value = 2 * (1 - norm.cdf(abs(dm)))         # two-sided test
    return {"mean d": d.mean(), "DM stat": dm, "p-value": p_value, "lags": lags}


def dm_table(fc, pairs, loss="squared"):
    """Runs the DM test for each (model, benchmark) pair in the forecasts table."""
    wide = fc.pivot(index="date", columns="model", values="forecast")
    actual = fc.groupby("date")["actual"].first().loc[wide.index]
    h = int(fc["horizon"].iloc[0])

    rows = {}
    for model, bench in pairs:
        res = diebold_mariano(actual, wide[model], wide[bench], loss=loss, h=h)
        if res["p-value"] >= 0.05:
            verdict = "no significant difference"
        elif res["DM stat"] < 0:
            verdict = f"{model} significantly better"
        else:
            verdict = f"{bench} significantly better"
        res["Verdict (5%)"] = verdict
        rows[f"{model} vs {bench}"] = res
    return pd.DataFrame(rows).T


# The comparisons the brief asks for (each model vs the benchmark, and the two
# mean models against each other), plus the historical-mean checks.
DM_PAIRS = [
    ("OLS", "Naive"),
    ("AR(1)", "Naive"),
    ("OLS", "AR(1)"),
    ("OLS", "Hist. mean"),
    ("AR(1)", "Hist. mean"),
]


if __name__ == "__main__":
    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.width", 200)          # show all columns on one line
    pd.set_option("display.max_columns", None)

    import os

    for h in [1, 5]:
        path = f"forecasts_h{h}.csv"
        if not os.path.exists(path):
            print(f"{path} not found - run models.py first.\n")
            continue

        fc = pd.read_csv(path, parse_dates=["date"])
        n = fc["date"].nunique()
        print("#" * 75)
        print(f"Mean race scoreboard, h = {h}, {n} out-of-sample forecasts "
              f"({fc['date'].min().date()} to {fc['date'].max().date()})")
        print("#" * 75, "\n")

        print("Against the zero (random walk) benchmark:")
        print(scoreboard(fc, benchmark="Naive"), "\n")

        print("Against the historical-mean benchmark:")
        print(scoreboard(fc, benchmark="Hist. mean"), "\n")

        print("Diebold-Mariano tests, squared-error loss (matches RMSE):")
        print(dm_table(fc, DM_PAIRS, loss="squared"), "\n")

        print("Diebold-Mariano tests, absolute-error loss (matches MAE):")
        print(dm_table(fc, DM_PAIRS, loss="absolute"), "\n")

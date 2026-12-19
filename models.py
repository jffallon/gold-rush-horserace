"""
models.py - Mean race: OLS and AR(1) forecasts of daily gold returns.

Quick use (from the app or reproduce.py):
    from models import run_mean_race
    result = run_mean_race(eval_share=0.30, h=1)
    result["scoreboard"], result["dm"], result["forecasts"]

Run directly to produce forecasts_h1.csv and forecasts_h5.csv:
    python3 models.py
"""

import os
import warnings

import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.arima.model import ARIMA

# The two explanatory variables OLS uses (both are YESTERDAY's values)
OLS_REGRESSORS = ["dxy_ret_lag1", "ry_chg_lag1"]


# ---------------------------------------------------------------
# Step 1: load the data and prepare it
# ---------------------------------------------------------------

def prepare_data(path="gold_data.xlsx"):
    """
    Loads the gold data and adds the lagged regressors.
    Uses the saved file if it exists (.xlsx or .csv); otherwise downloads
    fresh data with data.py (Part A's load_data function).
    """
    if os.path.exists(path):
        # Read the file. The first column holds the dates, so use it as
        # the row labels (the "index") and treat them as real dates.
        if path.endswith(".csv"):
            df = pd.read_csv(path, index_col=0, parse_dates=True)
        else:
            df = pd.read_excel(path, index_col=0, parse_dates=True)
    else:
        from data import load_data
        df = load_data()

    # shift(1) moves each value down one row, so today's row holds
    # YESTERDAY's value. These are the only regressors OLS may use,
    # because on the forecast day we already know yesterday's moves.
    df["dxy_ret_lag1"] = df["dxy_ret"].shift(1)
    df["ry_chg_lag1"] = df["ry_chg"].shift(1)

    # The first row now has no "yesterday", so it is empty. Drop it.
    return df.dropna()


def split_point(df, eval_share=0.30):
    """Number of rows in the estimation window (first 70% by default)."""
    return int(len(df) * (1 - eval_share))


# ---------------------------------------------------------------
# Step 2: fit the models on the ESTIMATION window only
# ---------------------------------------------------------------

def fit_ols(train):
    """
    OLS:  gold_ret(t) = b0 + b1 * dxy_ret(t-1) + b2 * ry_chg(t-1) + error
    HAC (Newey-West) standard errors make the t-stats robust to
    volatility clustering, which gold returns have.
    """
    y = train["gold_ret"]
    X = sm.add_constant(train[OLS_REGRESSORS])  # adds the b0 column of 1s
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})


def choose_arima_order(y, max_p=2, max_q=2):
    """
    Try every ARIMA(p, 0, q) with p and q from 0 to 2 and keep the one
    with the lowest AIC. d = 0 because gold_ret is already a return
    (stationary - your teammate's ADF test confirms this).
    """
    results = []
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # hide harmless fitting notices
                fit = ARIMA(y, order=(p, 0, q)).fit()
            results.append({"order": (p, 0, q), "AIC": fit.aic, "BIC": fit.bic})

    table = pd.DataFrame(results).sort_values("AIC").reset_index(drop=True)
    best_order = table.loc[0, "order"]
    return best_order, table


def fit_arima(y, order):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ARIMA(y, order=order).fit()


def diagnostics(residuals, lags=10):
    """
    Three checks on a model's residuals (the errors it makes):
      Ljung-Box:  is there autocorrelation left?   p > 0.05 = good, none left
      ARCH LM:    is there volatility clustering?   p < 0.05 = yes (expected for gold;
                                                     this is why GARCH exists)
      Jarque-Bera: are the residuals normal?        p < 0.05 = no, fat tails
    """
    lb_p = acorr_ljungbox(residuals, lags=[lags])["lb_pvalue"].iloc[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # hides a harmless library notice
        arch_p = het_arch(residuals, nlags=lags)[1]
    jb_p = jarque_bera(residuals)[1]
    return pd.Series({"Ljung-Box p": lb_p, "ARCH LM p": arch_p, "Jarque-Bera p": jb_p})


# ---------------------------------------------------------------
# Step 3: rolling out-of-sample forecasts
# ---------------------------------------------------------------

AR_ORDER = (1, 0, 0)  # our chosen ARIMA competitor: AR(1)


def ols_forecast(train, h):
    """
    Direct h-step OLS forecast.
    We regress the return h days ahead on TODAY's dollar and yield moves:
        gold_ret(s+h) = b0 + b1 * dxy_ret(s) + b2 * ry_chg(s) + error
    For h = 1 this is exactly the Step 2 model (yesterday's moves -> today).
    Then we plug in the LAST day's moves to forecast h days ahead.
    """
    X = sm.add_constant(train[["dxy_ret", "ry_chg"]])
    y = train["gold_ret"].shift(-h)            # the return h days later
    fit = sm.OLS(y.iloc[:-h], X.iloc[:-h]).fit()  # last h rows have no future yet
    return float(fit.predict(X.iloc[[-1]]).iloc[0])


def ar1_params(train):
    """Fit AR(1) and return (mu, phi): the long-run mean and the AR coefficient."""
    fit = fit_arima(train["gold_ret"], AR_ORDER)
    return fit.params["const"], fit.params["ar.L1"]


def ar1_forecast(last_return, mu, phi, h):
    """
    AR(1) h-step forecast:  mu + phi^h * (last return - mu)
    Yesterday's deviation from the mean shrinks by phi each day ahead.
    """
    return mu + phi ** h * (last_return - mu)


def rolling_forecasts(df, n_est, h=1, window="expanding", refit_every=1, verbose=True,
                      window_len=None):
    """
    The forecasting horserace.

    For each forecast origin (a day on which we make a forecast):
      1. take only the data available up to and including that day
         (expanding = all past data; rolling = the most recent `window_len` days,
          which defaults to n_est)
      2. re-estimate the models (every `refit_every` days)
      3. forecast the return h days later

    Returns one table in the agreed format:
        date | actual | model | forecast | horizon
    where `date` is the day being forecast (not the origin).
    """
    rows = []
    origins = range(n_est - h, len(df) - h)   # so the first TARGET is day n_est
    mu = phi = None
    window_len = window_len or n_est

    for k, i in enumerate(origins):
        start = 0 if window == "expanding" else max(0, i + 1 - window_len)
        train = df.iloc[start:i + 1]           # data up to and including origin i
        target_date = df.index[i + h]
        actual = df["gold_ret"].iloc[i + h]

        if k % refit_every == 0:               # re-estimate AR(1)
            mu, phi = ar1_params(train)

        forecasts = {
            "Naive": 0.0,                      # random walk: expected return of zero
            "Hist. mean": train["gold_ret"].mean(),  # 2nd benchmark: average so far
            "OLS": ols_forecast(train, h),
            "AR(1)": ar1_forecast(train["gold_ret"].iloc[-1], mu, phi, h),
        }
        for model, f in forecasts.items():
            rows.append({"date": target_date, "actual": actual,
                         "model": model, "forecast": f, "horizon": h})

        if verbose and (k + 1) % 100 == 0:
            print(f"  {k + 1} of {len(origins)} forecasts done...")

    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# One call that runs the whole mean race (for the app and reproduce.py)
# ---------------------------------------------------------------

def run_mean_race(df=None, eval_share=0.30, h=1, window="expanding",
                  window_len=None, refit_every=1, verbose=False):
    """
    Runs the full mean race and returns a dictionary:
        "forecasts":  date | actual | model | forecast | horizon   (one row per model per day)
        "scoreboard": RMSE, MAE and ratios vs the zero forecast
        "dm":         Diebold-Mariano tests (squared-error loss)
        "settings":   the settings used, for display

    Checks the inputs first and raises ValueError with a readable message,
    so the app can show the message instead of crashing.

    The report numbers use the defaults: eval_share=0.30, window="expanding",
    refit_every=1, with h = 1 and h = 5.
    """
    from evaluation import DM_PAIRS, dm_table, scoreboard

    if df is None:
        df = prepare_data()

    if not 0.05 <= eval_share <= 0.60:
        raise ValueError("The evaluation window must be between 5% and 60% of the sample.")
    if int(h) != h or not 1 <= h <= 20:
        raise ValueError("The forecast horizon must be a whole number of days from 1 to 20.")
    h = int(h)
    if window not in ("expanding", "rolling"):
        raise ValueError('window must be "expanding" or "rolling".')

    n_est = split_point(df, eval_share)
    n_eval = len(df) - n_est
    if n_est < 250:
        raise ValueError(f"The estimation window has only {n_est} days; it needs at least 250.")
    if n_eval < 250:
        raise ValueError(f"The evaluation window has only {n_eval} days; the brief requires "
                         f"at least 250 daily forecasts. Choose a larger evaluation share.")
    if window == "rolling" and window_len is not None and window_len < 100:
        raise ValueError("A rolling window needs at least 100 days.")

    fc = rolling_forecasts(df, n_est, h=h, window=window, window_len=window_len,
                           refit_every=refit_every, verbose=verbose)
    return {
        "forecasts": fc,
        "scoreboard": scoreboard(fc, benchmark="Naive"),
        "dm": dm_table(fc, DM_PAIRS, loss="squared"),
        "settings": {
            "estimation window": f"{df.index[0].date()} to {df.index[n_est - 1].date()} ({n_est} days)",
            "evaluation window": f"{df.index[n_est].date()} to {df.index[-1].date()} ({n_eval} days)",
            "horizon": h, "window": window, "re-estimated every": f"{refit_every} day(s)",
        },
    }


# This block only runs when you run this file directly
# (python3 models.py), not when another file imports it.
if __name__ == "__main__":
    import time

    pd.set_option("display.float_format", "{:.4f}".format)

    # Set to True to print the Step 2 estimation results again
    SHOW_STEP2 = False

    df = prepare_data()
    n_est = split_point(df)

    # ---------- Steps 3 and 6: one-day and five-day horizons ----------
    HORIZONS = [1, 5]
    for h in HORIZONS:
        print(f"Rolling {h}-step forecasts, expanding window, re-estimated every day")
        t0 = time.time()
        fc = rolling_forecasts(df, n_est, h=h)
        print(f"Finished in {time.time() - t0:.0f} seconds\n")

        # Wide view: one column per model, easier to read
        wide = fc.pivot(index="date", columns="model", values="forecast")
        wide.insert(0, "actual", fc.groupby("date")["actual"].first())
        print("First 5 forecast days:\n", wide.head(), "\n")
        print("Number of forecasts per model:", len(wide))

        fc.to_csv(f"forecasts_h{h}.csv", index=False)
        print(f"Saved forecasts_h{h}.csv (for the app and reproduce.py)\n")

    if not SHOW_STEP2:
        raise SystemExit

    # ---------- Step 2 (in-sample results, only if SHOW_STEP2 = True) ----------
    print()
    n_est = split_point(df)
    train = df.iloc[:n_est]  # estimation window ONLY - never peek at the rest

    print("Estimation window:", train.index[0].date(), "to", train.index[-1].date(),
          f"({len(train)} days)\n")

    # --- OLS ---
    ols = fit_ols(train)
    print("=" * 60, "\nOLS with lagged regressors\n", "=" * 60)
    print(ols.summary().tables[1])
    print(f"R-squared: {ols.rsquared:.4f}\n")

    # --- ARIMA order selection ---
    order, table = choose_arima_order(train["gold_ret"])
    print("=" * 60, "\nARIMA order selection (lower AIC = better)\n", "=" * 60)
    print(table.to_string(index=False))
    print(f"\nChosen order: ARIMA{order}\n")

    arima = fit_arima(train["gold_ret"], order)
    print(arima.summary().tables[1], "\n")

    # --- Diagnostics ---
    print("=" * 60, "\nResidual diagnostics\n", "=" * 60)
    diag = pd.DataFrame({
        "OLS": diagnostics(ols.resid),
        f"ARIMA{order}": diagnostics(arima.resid),
    })
    print(diag)

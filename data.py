"""
data.py - Person A: data download, cleaning, descriptive statistics and charts.

Target:      Gold futures (GC=F, Yahoo Finance)
Explanatory: US dollar index (DX-Y.NYB, Yahoo Finance)
             US 10-year real yield (DFII10, FRED)

Other files (models, app, reproduce.py) should just do:
    from data import load_data
    df = load_data()

Run this file directly to print the descriptive stats and tests and to save the charts:
    python data.py
"""

import os

import numpy as np
import pandas as pd
import yfinance as yf

# Fixed dates so everyone (and the grader) gets exactly the same numbers
START = "2015-01-01"
END = "2025-12-31"

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"


def download_yahoo(tickers, start=START, end=END, retries=3):
    """
    Daily closing prices from Yahoo Finance, one column per ticker.
    Tickers are downloaded one at a time (threads=False) because downloading
    several at once can trigger yfinance's 'database is locked' cache error.
    """
    import time

    columns = {}
    for t in tickers:
        for attempt in range(1, retries + 1):
            raw = yf.download(t, start=start, end=end, auto_adjust=True,
                              progress=False, threads=False)
            if not raw.empty:
                close = raw["Close"]
                if isinstance(close, pd.DataFrame):  # newer yfinance returns a 1-column frame
                    close = close.iloc[:, 0]
                columns[t] = close
                break
            time.sleep(2 * attempt)
        else:
            raise RuntimeError(f"Could not download {t} from Yahoo Finance after "
                               f"{retries} tries. Wait a minute and run again.")
    return pd.DataFrame(columns)


def download_fred(series_id, start=START, end=END):
    """Daily series from FRED. Missing days are stored as '.' in FRED's CSV."""
    s = pd.read_csv(FRED_URL.format(series_id), index_col=0, parse_dates=True, na_values=".")
    s = s.iloc[:, 0].rename(series_id)
    return s.loc[start:end]


def load_data(start=START, end=END):
    """
    Returns one clean DataFrame indexed by date with:
        gold      gold price (level)
        dxy       dollar index (level)
        ry        10y real yield, in %
        gold_ret  daily gold log return, in %
        dxy_ret   daily dollar index log return, in %
        ry_chg    daily change in the real yield, in percentage points

    Missing values: we keep only days on which all three series have a value
    (an inner join, then drop rows with any gap). The gaps are almost all
    exchange or US bank holidays, so no values are made up by filling.
    """
    yahoo = download_yahoo(["GC=F", "DX-Y.NYB"], start, end)
    yahoo = yahoo.rename(columns={"GC=F": "gold", "DX-Y.NYB": "dxy"})
    ry = download_fred("DFII10", start, end).rename("ry")

    df = yahoo.join(ry, how="inner").dropna()
    if df.empty:
        raise RuntimeError("No overlapping dates between the three series - check the downloads.")

    df["gold_ret"] = 100 * np.log(df["gold"]).diff()
    df["dxy_ret"] = 100 * np.log(df["dxy"]).diff()
    df["ry_chg"] = df["ry"].diff()

    return df.dropna()


# ----------------------------------------------------------------------
# Everything below is only for the report's Data section
# ----------------------------------------------------------------------

def descriptive_stats(df):
    from scipy import stats

    cols = ["gold_ret", "dxy_ret", "ry_chg"]
    out = pd.DataFrame(index=cols)
    out["obs"] = df[cols].count()
    out["mean"] = df[cols].mean()
    out["std"] = df[cols].std()
    out["min"] = df[cols].min()
    out["max"] = df[cols].max()
    out["skew"] = df[cols].skew()
    out["excess_kurt"] = df[cols].kurt()  # 0 for a normal distribution
    out["jarque_bera_p"] = [stats.jarque_bera(df[c]).pvalue for c in cols]
    return out


def adf_tests(df):
    """ADF test: p < 0.05 means we reject a unit root, i.e. the series is stationary."""
    from statsmodels.tsa.stattools import adfuller

    rows = {}
    for col in ["gold", "gold_ret", "dxy_ret", "ry_chg"]:
        stat, p, *_ = adfuller(df[col], autolag="AIC")
        rows[col] = {"adf_stat": stat, "p_value": p, "stationary": p < 0.05}
    return pd.DataFrame(rows).T


def arch_check(df, lags=10):
    """Ljung-Box on returns and squared returns. Small p on squared returns = volatility clustering."""
    from statsmodels.stats.diagnostic import acorr_ljungbox

    r = df["gold_ret"]
    return pd.DataFrame({
        "returns_p": acorr_ljungbox(r, lags=[lags])["lb_pvalue"].values,
        "squared_returns_p": acorr_ljungbox(r ** 2, lags=[lags])["lb_pvalue"].values,
    }, index=[f"lag {lags}"])


def make_charts(df, folder="figures"):
    import matplotlib.pyplot as plt
    from scipy import stats
    from statsmodels.graphics.tsaplots import plot_acf

    os.makedirs(folder, exist_ok=True)
    r = df["gold_ret"]

    # 1. Price level
    fig, ax = plt.subplots(figsize=(9, 4))
    df["gold"].plot(ax=ax)
    ax.set_title("Gold futures price (USD/oz)")
    fig.tight_layout(); fig.savefig(f"{folder}/fig1_gold_price.png", dpi=150); plt.close(fig)

    # 2. Daily returns - shows volatility clustering
    fig, ax = plt.subplots(figsize=(9, 4))
    r.plot(ax=ax, linewidth=0.6)
    ax.set_title("Gold daily log returns (%)")
    fig.tight_layout(); fig.savefig(f"{folder}/fig2_gold_returns.png", dpi=150); plt.close(fig)

    # 3. Histogram vs normal - shows fat tails
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(r, bins=100, density=True, alpha=0.6, label="Gold returns")
    x = np.linspace(r.min(), r.max(), 300)
    ax.plot(x, stats.norm.pdf(x, r.mean(), r.std()), label="Normal")
    ax.set_title("Distribution of gold returns vs normal"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{folder}/fig3_histogram.png", dpi=150); plt.close(fig)

    # 4. ACF of returns and squared returns
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    plot_acf(r, lags=20, ax=axes[0], title="ACF of returns")
    plot_acf(r ** 2, lags=20, ax=axes[1], title="ACF of squared returns")
    fig.tight_layout(); fig.savefig(f"{folder}/fig4_acf.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)  # hides harmless library notices
    pd.set_option("display.float_format", "{:.4f}".format)

    df = load_data()
    print(f"Sample: {df.index[0].date()} to {df.index[-1].date()}, {len(df)} trading days\n")

    print("Descriptive statistics\n", descriptive_stats(df), "\n")
    print("ADF tests\n", adf_tests(df), "\n")
    print("Ljung-Box (autocorrelation) tests\n", arch_check(df), "\n")

    df.to_csv("gold_data.csv")
    make_charts(df)
    print("Saved gold_data.csv and charts in figures/")

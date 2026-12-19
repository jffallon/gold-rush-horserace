"""
reproduce.py - Reproduces every number shown in the app and the report.

    pip3 install -r requirements.txt
    python3 reproduce.py

It loads the data (gold_data.xlsx if present, otherwise downloads it with data.py),
runs both races with the report settings, and prints the scoreboards and DM tests.
Takes about 3-5 minutes because every model is re-estimated at every forecast origin.
"""

import warnings

import pandas as pd

from evaluation import DM_PAIRS, dm_table, scoreboard
from models import prepare_data, run_mean_race
from volatility import run_volatility_race

# Report settings - the app's default settings must be the same
EVAL_SHARE = 0.30
HORIZONS = [1, 5]

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)

    df = prepare_data("gold_data.csv")
    df.index = pd.to_datetime(df.index, format="%d/%m/%Y")
    print(f"Data: {df.index[0].date()} to {df.index[-1].date()}, {len(df)} trading days\n")

    # ------------------------------------------------------------------
    # Race 1: the conditional MEAN (OLS, AR(1) vs naive benchmarks)
    # ------------------------------------------------------------------
    for h in HORIZONS:
        res = run_mean_race(df, eval_share=EVAL_SHARE, h=h, verbose=True)
        fc = res["forecasts"]
        print("=" * 80)
        print(f"MEAN RACE, h = {h}")
        for k, v in res["settings"].items():
            print(f"  {k}: {v}")
        print("=" * 80)
        print("\nScoreboard vs the zero (random walk) forecast:")
        print(res["scoreboard"])
        print("\nScoreboard vs the historical-mean forecast:")
        print(scoreboard(fc, benchmark="Hist. mean"))
        print("\nDiebold-Mariano tests, squared-error loss:")
        print(res["dm"])
        print("\nDiebold-Mariano tests, absolute-error loss:")
        print(dm_table(fc, DM_PAIRS, loss="absolute"), "\n")

    # ------------------------------------------------------------------
    # Race 2: the conditional VARIANCE (GARCH vs naive benchmark)
    # TODO (volatility teammate): add run_volatility_race here once it exists, e.g.
    #     from volatility import run_volatility_race
    #     res = run_volatility_race(df, eval_share=EVAL_SHARE, h=h)
    #     print(scoreboard(res["forecasts"], losses=("RMSE", "QLIKE")))
    #     print(dm_table(res["forecasts"], [("GARCH", "Naive")], loss="qlike"))
    # ------------------------------------------------------------------

    for h in HORIZONS:
        res = run_volatility_race(df, eval_share=EVAL_SHARE, h=h)
        print(f"\nVOLATILITY RACE, h = {h}")
        print(res["scoreboard"])
        print("\nDiebold–Mariano test, QLIKE loss:")
        print(res["dm"])

"""
robustness.py - Appendix check: does a ROLLING window change the mean-race results?

The main results use an expanding window (all data since 2015).
Here every model is re-estimated each day on only the most recent 500 trading days
(about 2 years), so old relationships are "forgotten". If the gold - real yield link
broke down after 2022, OLS should do better here than with the expanding window.

Run (needs forecasts_h1.csv from models.py for the comparison):
    python3 robustness.py
"""

import os
import time

import pandas as pd

from evaluation import dm_table, scoreboard
from models import prepare_data, rolling_forecasts, split_point

WINDOW_LEN = 500   # trading days, about 2 years
H = 1

if __name__ == "__main__":
    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)

    df = prepare_data()
    n_est = split_point(df)

    # --- rolling-window forecasts (same evaluation days as the main results) ---
    path = f"forecasts_h{H}_rolling{WINDOW_LEN}.csv"
    print(f"Rolling {WINDOW_LEN}-day window, h = {H}, re-estimated every day")
    t0 = time.time()
    rolling = rolling_forecasts(df, n_est, h=H, window="rolling", window_len=WINDOW_LEN)
    print(f"Finished in {time.time() - t0:.0f} seconds\n")
    rolling.to_csv(path, index=False)

    expanding = pd.read_csv(f"forecasts_h{H}.csv", parse_dates=["date"])

    # --- side-by-side comparison of RMSE ratios vs the zero forecast ---
    comparison = pd.DataFrame({
        "Expanding RMSE ratio": scoreboard(expanding)["RMSE ratio"],
        f"Rolling {WINDOW_LEN} RMSE ratio": scoreboard(rolling)["RMSE ratio"],
    }).drop("Naive")
    print("RMSE ratio vs the zero forecast (below 1 = beats it):")
    print(comparison, "\n")

    pairs = [("OLS", "Naive"), ("AR(1)", "Naive"), ("OLS", "AR(1)"), ("AR(1)", "Hist. mean")]
    print("Diebold-Mariano tests, squared-error loss - EXPANDING window (main results):")
    print(dm_table(expanding, pairs), "\n")
    print(f"Diebold-Mariano tests, squared-error loss - ROLLING {WINDOW_LEN}-day window:")
    print(dm_table(rolling, pairs), "\n")

    print(f"Saved {path}")

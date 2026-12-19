# Gold Rush: the forecasting horserace (Streamlit app, Part D)

The app races forecasts of the **daily gold futures return** against each other:

- **Mean race:** OLS (yesterday's dollar and real-yield moves) and AR(1)
  against two benchmarks, Naive (a 0% forecast) and the historical mean.
- **Volatility race:** GARCH(1,1) with Student-t errors against a naive variance forecast
  (the variance of all returns so far), scored with RMSE and QLIKE.

You choose the **evaluation window** (10% to 40% of the sample) and the **forecast horizon**
(h = 1 or h = 5). For each race the app shows a scoreboard (losses and ratios to the
benchmark), Diebold-Mariano tests, forecasts against the actual values, and cumulative loss
differentials ("who is winning as time goes by").

**Theme: Gold Rush.** Models that beat the benchmark (ratio below 1) "strike gold" 💰, models
that lose "come up empty" 🪨, and in the Diebold-Mariano test a win that is not
significant at 5% might just be "fool's gold" ✨. The colours are set in `.streamlit/config.toml`
(Streamlit reads it automatically when you start the app from this folder).

**The default settings (30% evaluation window, expanding window) give exactly the
report and `reproduce.py` numbers** for both races.

## Files

The app looks for files next to `app.py` and in the `mean_race` sub-folder:

| File | From |
|---|---|
| `app.py`, `.streamlit/config.toml` | Part D (this app and its gold colour scheme) |
| `mean_race/models.py`, `mean_race/evaluation.py` | Mean race (Parts B and C) |
| `mean_race/volatility.py` | Volatility race (GARCH) |
| `mean_race/reproduce.py` | Reproduces every number in the app and the report (see below) |
| `mean_race/data.py`, `mean_race/gold_data.csv` | Data (Part A) |
| `mean_race/forecasts_h1.csv`, `forecasts_h5.csv`, `forecasts_h1_rolling500.csv` | Mean race (saved forecasts) |
| `mean_race/volatility_forecasts_h1.csv`, `volatility_forecasts_h5.csv` | Volatility race (saved forecasts) |
| `mean_race/plots.py`, `mean_race/robustness.py`, `mean_race/figures/` | Report figures and the rolling-window robustness check |

If `gold_data.csv` and `data.py` are missing, the app still opens in **saved mode**: it shows
the saved forecasts for the report settings only.

## How to run the app on Windows

1. Install Python 3.10 or newer from https://www.python.org/downloads/
   (tick **"Add Python to PATH"** during installation).
2. Open **Command Prompt** (press the Windows key, type `cmd`, press Enter).
3. Go to the folder with `app.py`, for example:
   ```
   cd C:\Users\YourName\Downloads\partD_app_updated
   ```
4. Install the packages (only needed once):
   ```
   pip install -r requirements.txt
   ```
5. Start the app:
   ```
   streamlit run app.py
   ```
   Your browser opens the app at http://localhost:8501. To stop it, go back to
   Command Prompt and press `Ctrl + C`.

If `pip` or `streamlit` is "not recognized", use `python -m pip install -r requirements.txt`
and `python -m streamlit run app.py` instead.

## How to run the app on Mac

1. Install Python 3.10 or newer from https://www.python.org/downloads/ if it is not
   already installed (check with `python3 --version` in Terminal).
2. Open **Terminal** (press Cmd + Space, type `Terminal`, press Enter).
3. Go to the folder with `app.py`. Type `cd ` (with a space), drag the unzipped folder
   onto the Terminal window, and press Enter. For example:
   ```
   cd ~/Downloads/partD_app_updated
   ```
4. Install the packages (only needed once):
   ```
   python3 -m pip install -r requirements.txt
   ```
5. Start the app:
   ```
   python3 -m streamlit run app.py
   ```
   If it asks for an email address, just press Enter. Your browser opens the app at
   http://localhost:8501. To stop it, go back to Terminal and press `Ctrl + C`.

**Speed:** each new setting re-estimates every model (including GARCH) at every forecast day,
which takes about 2 minutes. The app remembers (caches) each result, so going back to a
setting is instant. The first screen (30%, h = 1) also takes about 2 minutes the first time.

## Reproduce every number in the report

`mean_race/reproduce.py` loads the data, re-estimates both races with the report settings
(30% evaluation window, expanding window, re-estimated every day, h = 1 and h = 5) and
prints every scoreboard and Diebold-Mariano test. It takes about 3-5 minutes.

After installing the packages (step 4 above), from the folder with `app.py`:

**Mac:**
```
cd mean_race
python3 reproduce.py
```

**Windows:**
```
cd mean_race
python reproduce.py
```

The default view of the app (30% evaluation window, expanding window) shows the same numbers.

## Data

`mean_race/gold_data.csv` contains daily data from 5 January 2015 to 30 December 2025
(2,744 trading days), downloaded on [1 December 2026]:

| Series | Source | Code |
|---|---|---|
| Gold futures price | Yahoo Finance | `GC=F` |
| US dollar index | Yahoo Finance | `DX-Y.NYB` |
| US 10-year real yield (TIPS) | FRED (Federal Reserve Bank of St. Louis) | `DFII10` |

Returns are daily log returns in % (`gold_ret`, `dxy_ret`); the real yield is used as its
daily change in percentage points (`ry_chg`).

**Missing values and non-trading days:** only days on which all three series have a value
are kept; the gaps are almost all exchange or US bank holidays. No values are filled in or
interpolated. `mean_race/data.py` downloads the same data again from the same sources.

**Please do not open and re-save `gold_data.csv` in Excel:** Excel can change the date
format (for example 2015-01-05 to 05/01/2015), which can swap days and months.

## AI use

This code was written with the help of Claude (AI), as declared in the report's AI-use statement.

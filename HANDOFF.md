# Hand-off: mean race code (OLS and AR(1)) and shared evaluation code

**From:** the mean-race member (Parts B and C, mean race)
**For:** the app teammate (Part D) and the volatility-race teammate (GARCH)
**Project:** FIN41660 Forecasting Horserace, gold futures, due Friday 18 December 2026, 11:30 pm

---

## 1. What is in this package

| File | What it is | Who needs it |
|---|---|---|
| `models.py` | Mean race: data preparation, OLS and AR(1), rolling out-of-sample forecasts, and `run_mean_race()`, which runs everything in one call | App, reproduce.py |
| `evaluation.py` | **Shared by both races:** RMSE, MAE, QLIKE, loss ratios, and the Diebold–Mariano test with a HAC variance (written by hand, as the brief requires) | Everyone |
| `plots.py` | Report figures for the mean race (saved in `figures/`) | Report |
| `robustness.py` | Appendix check using a rolling 500-day window | Report |
| `reproduce.py` | Prints every mean-race number. **Has a marked TODO for the volatility race** | Everyone |
| `app_example.py` | A **minimal** Streamlit example showing how the app can call the code. It is a starting point, not the finished app | App |
| `requirements.txt` | Libraries for the whole project | Everyone |
| `forecasts_h1.csv`, `forecasts_h5.csv`, `forecasts_h1_rolling500.csv` | Saved mean-race forecasts | App (for quick prototyping) |
| `figures/` | 4 mean-race charts | Report |

`data.py` and `gold_data.xlsx` come from the data teammate (Part A) and must be in the same folder.

Install everything once with:

```
pip3 install -r requirements.txt
```

---

## 2. Shared settings: everyone must use these

The brief requires the app, `reproduce.py` and the report to show **the same numbers**. That only works if all three use the same settings.

| Setting | Value | Notes |
|---|---|---|
| Data | `gold_data.xlsx` (2015-01-05 to 2025-12-30) | `prepare_data()` uses this file. If it is missing, it **downloads** with `data.py`, and freshly downloaded data can differ slightly. **Proposal:** treat `gold_data.xlsx` as the official snapshot and include it in the ZIP (it is small) |
| Target | `gold_ret`: daily log return of gold futures, in % | |
| Split | First 70% for estimation, last 30% for evaluation | Estimation: 2015-01-06 to **2022-09-09** (1,920 days). Evaluation: **2022-09-12** to 2025-12-30 (823 days) |
| Window | Expanding (all data up to each forecast day) | A rolling 500-day window is only a robustness check |
| Re-estimation | Every day | |
| Horizons | h = 1 (required) and h = 5 (extra credit) | h = 5 means "the return 5 trading days after the forecast day" |
| Forecast table format | `date, actual, model, forecast, horizon`, one row per model per day | `date` is the day being forecast, not the day the forecast was made |
| Mean-race benchmarks | **Naive** = 0% (random walk); **Hist. mean** = average return so far | |

---

## 3. For the app teammate

### The one function you need

```python
from models import prepare_data, run_mean_race

df = prepare_data()                       # load once
res = run_mean_race(df, eval_share=0.30, h=1)
```

`run_mean_race(df, eval_share, h, window="expanding", window_len=None, refit_every=1)` returns a dictionary:

| Key | Contents |
|---|---|
| `res["forecasts"]` | Table: `date, actual, model, forecast, horizon`. Models: `OLS`, `AR(1)`, `Naive`, `Hist. mean` |
| `res["scoreboard"]` | RMSE, MAE, ratios against the zero forecast, and "Beats benchmark?" |
| `res["dm"]` | DM tests: `mean d`, `DM stat`, `p-value`, `lags`, `Verdict (5%)` |
| `res["settings"]` | Text describing the windows and settings, for display |

**Invalid inputs do not crash the app.** If the user picks an evaluation window that is too small (fewer than 250 forecasts, which the brief forbids) or an impossible horizon, `run_mean_race` raises a `ValueError` with a readable message. Catch it and show it:

```python
try:
    res = run_mean_race(df, eval_share=share, h=h)
except ValueError as err:
    st.error(str(err))
    st.stop()
```

For gold, the smallest valid evaluation share is about **10%** (275 forecasts), so a slider from 10% to 40% is safe.

### Other useful functions

```python
from evaluation import scoreboard, dm_table, loss_series, DM_PAIRS

scoreboard(fc, benchmark="Hist. mean")      # scoreboard against the second benchmark
dm_table(fc, DM_PAIRS, loss="absolute")     # DM tests on absolute errors (matches MAE)
loss_series(actual, forecast)               # daily squared errors, for the cumulative-loss chart
```

### Speed: important

Each run re-estimates the models at every one of the roughly 823 forecast days. That takes **about 1–2 minutes** per setting on a laptop. To keep the app usable:

1. **Cache the results.** In Streamlit, put `@st.cache_data` on the function that calls `run_mean_race`, as `app_example.py` does. Each setting combination is then computed once, and it is instant after that.
2. **Optional:** pre-compute the default settings (30%, h = 1 and h = 5) when the app starts, so the first screen loads quickly.
3. **Do not change `refit_every`** in the app's default view. The report numbers use daily re-estimation (`refit_every=1`). A faster "every 5 days" mode is fine as an extra option, but it must be labelled, because its numbers will differ slightly.

### Checklist from the brief (mean race)

- [ ] User can change the **evaluation window length** and the **forecast horizon**, and the results update
- [ ] **Scoreboard** with losses, ratios and DM p-values
- [ ] **Forecasts against realised values** over the evaluation window
- [ ] **Cumulative loss differentials** ("who is winning as time goes by")
- [ ] Does not crash on invalid inputs
- [ ] Default settings give exactly the report and `reproduce.py` numbers

`app_example.py` already does each of these in a basic way (run it with `streamlit run app_example.py`). Use it as a reference, then design the real app or game however you like.

### Interpretation notes to show in the app

- Forecasts are **much smaller** than actual moves (about ±0.3% against ±5%). Plot them on their own axis, or they look like a flat line.
- **At h = 5, ignore the "AR(1) vs Hist. mean" DM result.** At that horizon the AR(1) forecast has converged to the historical mean (mean loss difference is 0.0000), so the test is not meaningful even if it prints p < 0.05.

---

## 4. For the volatility-race teammate (GARCH)

The evaluation code is **already written and tested for your race**. You only need to produce forecasts in the shared table format, and everything else (losses, ratios, DM tests) works.

### What your forecast table should look like

| Column | For the volatility race |
|---|---|
| `date` | The day being forecast |
| `actual` | **Realised variance proxy:** the squared return on that day, `gold_ret ** 2` |
| `model` | e.g. `"GARCH"`, `"Naive"` |
| `forecast` | **Variance** forecast for that day (in %², the same units as `gold_ret ** 2`) |
| `horizon` | 1 or 5 |

### Then score it with the shared functions

```python
from evaluation import scoreboard, dm_table

scoreboard(vol_fc, benchmark="Naive", losses=("RMSE", "QLIKE"))   # RMSE on variance + QLIKE, with ratios
dm_table(vol_fc, [("GARCH", "Naive")], loss="qlike")              # DM test on QLIKE
dm_table(vol_fc, [("GARCH", "Naive")], loss="squared")            # DM test on squared variance errors
```

**About QLIKE** (from `evaluation.py`):
- The scoreboard uses QLIKE = proxy/f − log(proxy/f) − 1. It is 0 for a perfect forecast and positive otherwise, so ratios make sense. Days with a return of exactly 0 are skipped, because log(0) is undefined. There are 14 such days in the full sample. Please mention this in the report.
- The DM test uses the equivalent form log(f) + proxy/f. That differs only by a term that doesn't depend on the forecast, so the test is identical and it handles zero returns.

These functions were tested on a dummy volatility race (a 60-day squared-return average against the sample variance) to make sure they run, but **please check the numbers yourself**.

### Evidence that GARCH is needed (from the mean-race diagnostics)

On the estimation window, the ARCH LM test on both the OLS and AR(1) residuals has **p = 0.0000** (10 lags). That is strong volatility clustering. Jarque–Bera also has p = 0.0000 (fat tails), which supports using a **t-distribution** for the GARCH errors.

### Suggestions, for you to decide

- **Library:** `arch` (`from arch import arch_model`). It is already in `requirements.txt`. Returns are already in %, which is the scale `arch` prefers.
- **Structure:** you can copy the loop in `rolling_forecasts()` in `models.py`. It has the same origins and the same expanding window, and at each day it uses only the data up to that day, re-fits, forecasts h days ahead, and stores one row per model.
- **h-step variance:** with `arch`, `fit.forecast(horizon=h).variance.iloc[-1, h - 1]` gives the variance forecast for day t + h.
- **Naive variance benchmark:** for example, the sample variance of returns up to the forecast day, or the average squared return over the last 20 days. Choose one and justify it.
- **Wrapper:** a `run_volatility_race(df, eval_share, h)` function that returns `{"forecasts", "scoreboard", "dm", "settings"}` (the same shape as `run_mean_race`) would let the app and `reproduce.py` treat both races the same way. There is a marked TODO for it in `reproduce.py`.
- **Brief reminder:** GARCH forecasts the variance, OLS and AR(1) forecast the mean, so they are two separate races. They only compete directly if you compare OLS, ARIMA and ARIMA-GARCH.

---

## 5. Mean-race results (for the report, video and app text)

**h = 1, expanding window, 823 forecasts (12 September 2022 to 30 December 2025):**

| Model | RMSE ratio vs zero | DM vs zero (p) | Verdict |
|---|---|---|---|
| AR(1) | 0.9971 | 0.007 | Beats zero, **but equal to the historical mean** (p = 0.78), so the edge is only the drift |
| Hist. mean | 0.9974 | n/a | Second benchmark |
| OLS | 1.0137 | 0.016 | **Significantly worse than zero** |

**h = 5:** both models collapse towards the historical mean. No model significantly beats the historical mean.

**Rolling 500-day window (robustness):** OLS improves to 0.9986 (no longer losing), but nothing is significant. This points to a **structural break** in the gold–real yield relationship after 2022.

**In one sentence:** daily gold returns show no exploitable predictability. OLS fails out of sample because the real-yield relationship broke down, and AR(1)'s small edge comes only from gold's upward drift.

---

## 6. Things to agree as a group

1. **Data snapshot:** use `gold_data.xlsx` as the official data and include it in the ZIP (see section 2).
2. **The volatility race's naive benchmark**, and whether to also compare OLS, ARIMA and ARIMA-GARCH.
3. **README:** the brief requires one with run instructions. Suggested contents: `pip3 install -r requirements.txt`, then `python3 reproduce.py` and `streamlit run app.py`.
4. **Python version:** tested with Python 3.13 and 3.15.
5. **AI-use log:** each member should record examples as they go. The brief needs 3–6 prompts and at least one case where the AI output was wrong.

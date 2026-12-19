"""
app_example.py - A MINIMAL starting point showing how the app can use the mean-race code.
This is not the finished app (that is the app teammate's part); it shows the calls,
the caching and the error handling, so the real app can be built around them.

Run:
    pip3 install streamlit
    streamlit run app_example.py
"""

import pandas as pd
import streamlit as st

from evaluation import loss_series
from models import prepare_data, run_mean_race

st.set_page_config(page_title="Gold forecasting horserace - mean race", layout="wide")
st.title("Gold forecasting horserace - mean race (example)")


@st.cache_data(show_spinner=False)
def load():
    return prepare_data()


@st.cache_data(show_spinner=False)
def race(eval_share, h, window):
    # Cached: each combination of settings is computed once (about 1-2 minutes),
    # then it is instant when the user comes back to it.
    return run_mean_race(load(), eval_share=eval_share, h=h, window=window,
                         window_len=500 if window == "rolling" else None)


# --- Controls (the brief requires evaluation window and horizon) ---
c1, c2, c3 = st.columns(3)
eval_pct = c1.slider("Evaluation window (% of sample)", 10, 40, 30, step=5)
h = c2.selectbox("Forecast horizon (days)", [1, 5], index=0)
window = c3.selectbox("Estimation window", ["expanding", "rolling"], index=0)

try:
    with st.spinner("Re-estimating the models at every forecast origin..."):
        res = race(eval_pct / 100, h, window)
except ValueError as err:          # invalid settings -> message, not a crash
    st.error(str(err))
    st.stop()

st.caption(" | ".join(f"{k}: {v}" for k, v in res["settings"].items()))

# --- Scoreboard and DM tests ---
st.subheader("Scoreboard (ratio below 1 = beats the zero forecast)")
st.dataframe(res["scoreboard"].style.format(precision=4))
st.subheader("Diebold-Mariano tests (squared-error loss)")
st.dataframe(res["dm"].style.format(precision=4, subset=["mean d", "DM stat", "p-value"]))

# --- Charts ---
fc = res["forecasts"]
wide = fc.pivot(index="date", columns="model", values="forecast")
actual = fc.groupby("date")["actual"].first().loc[wide.index]

st.subheader("Who is winning as time goes by")
st.caption("Running total of (zero forecast's squared error - model's squared error). "
           "Rising = gaining on the zero forecast.")
naive_loss = loss_series(actual, wide["Naive"])
cum = pd.DataFrame({m: (naive_loss - loss_series(actual, wide[m])).cumsum()
                    for m in ["OLS", "AR(1)", "Hist. mean"]}, index=wide.index)
st.line_chart(cum)

st.subheader("Forecasts (note: much smaller than the actual moves)")
st.line_chart(wide[["OLS", "AR(1)", "Hist. mean", "Naive"]])

# =============================================================================
# Gold Rush: the Forecasting Horserace  -  Part D: the Streamlit app
# FIN41660 group project: forecasting daily GOLD FUTURES returns
#
# What this app does:
#   MEAN RACE (ready): four forecasts of tomorrow's gold return race each other
#       - Naive       = 0% (random walk)            -> main benchmark
#       - Hist. mean  = average return so far       -> second benchmark
#       - OLS         = yesterday's dollar and real-yield moves
#       - AR(1)       = yesterday's gold return
#   VOLATILITY RACE (ready): tomorrow's VARIANCE of the gold return
#       - GARCH(1,1) with Student-t errors
#       - Naive       = sample variance of all returns so far  -> benchmark
#
#   The user picks the evaluation window (% of the sample) and the horizon
#   (h = 1 or h = 5). The app then shows:
#     - a scoreboard: RMSE, MAE, ratios to the benchmark, Diebold-Mariano tests
#     - forecasts against the actual returns
#     - cumulative loss differentials ("who is winning as time goes by")
#
# Where the numbers come from:
#   All the modelling is our teammates' code (models.py, volatility.py and
#   evaluation.py). This app only CALLS run_mean_race() and
#   run_volatility_race() and draws the results.
#
#   Two modes, chosen automatically:
#     LIVE MODE   - if gold_data.csv / .xlsx (or data.py) is in the folder, the models
#                   are re-estimated for whatever settings the user picks.
#     SAVED MODE  - if not, the app shows the teammate's saved forecasts
#                   (forecasts_h*.csv, volatility_forecasts_h*.csv). Only the report
#                   settings (30% evaluation window) are available then.
#
# AI-use note: this code was written with the help of Claude (AI).
#
# How to run (Windows, in Command Prompt, inside this folder):
#   pip install -r requirements.txt
#   streamlit run app.py
# =============================================================================

# --- Import the packages we need ---------------------------------------------
import sys
from pathlib import Path

import pandas as pd                       # tables ("DataFrames")
import plotly.graph_objects as go         # interactive charts
from plotly.subplots import make_subplots # charts with two panels
import streamlit as st                    # turns this script into a web app


# --- Find the teammate's code (models.py, evaluation.py) ---------------------
# It can sit in the same folder as app.py, or in a "mean_race" sub-folder.
# Python only looks in certain folders for code, so we add both to its list.
HERE = Path(__file__).parent
for folder in [HERE / "mean_race", HERE]:
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from evaluation import DM_PAIRS, dm_table, loss_series, scoreboard  # noqa: E402
from models import prepare_data, run_mean_race                      # noqa: E402
from volatility import run_volatility_race                          # noqa: E402

# The folder where models.py lives (the data and saved CSVs live there too).
CODE_DIR = Path(sys.modules["models"].__file__).parent


# --- Settings used in several places -----------------------------------------
# The report settings. The app's DEFAULT view must give exactly these numbers.
REPORT_EVAL_PCT = 30          # evaluation window = last 30% of the sample
MODELS = ["OLS", "AR(1)", "Hist. mean", "Naive"]
# Gold-rush colours: each model gets a metal or earth tone.
COLOURS = {"OLS": "#C8553D",        # copper
           "AR(1)": "#FFD700",      # bright gold
           "Hist. mean": "#7FB7A4", # verdigris (old copper)
           "Naive": "#A8A9AD",      # silver
           "GARCH": "#FFD700",      # bright gold
           "Actual": "#8C7B65"}     # river-bed brown


def find_file(name):
    """Looks for a file next to app.py, then next to models.py.
    Returns its path, or None if it is not there."""
    for folder in [HERE, CODE_DIR]:
        if (folder / name).exists():
            return folder / name
    return None


# The official data snapshot: gold_data.xlsx or gold_data.csv (either works).
DATA_FILE = find_file("gold_data.xlsx") or find_file("gold_data.csv")
HAVE_DATA_PY = find_file("data.py") is not None
LIVE_MODE = DATA_FILE is not None or HAVE_DATA_PY


# =============================================================================
# 1. GETTING THE RESULTS  (cached, so each setting is only computed once)
# =============================================================================
@st.cache_data(show_spinner=False)
def load_data():
    """Loads the saved data once (or downloads it with data.py if it is missing)."""
    if DATA_FILE is not None:
        return prepare_data(str(DATA_FILE))
    return prepare_data()   # no file: models.py downloads it with data.py


@st.cache_data(show_spinner=False)
def live_race(eval_share, h, window):
    """Runs the teammate's mean race. Takes 1-2 minutes the first time for
    each combination of settings; after that it is instant (cached)."""
    window_len = 500 if window == "rolling" else None
    return run_mean_race(load_data(), eval_share=eval_share, h=h,
                         window=window, window_len=window_len)


@st.cache_data(show_spinner=False)
def saved_race(h, window):
    """SAVED MODE: reads the teammate's saved forecasts and scores them with
    the same functions run_mean_race uses, so the numbers are identical."""
    name = "forecasts_h1_rolling500.csv" if window == "rolling" else f"forecasts_h{h}.csv"
    path = find_file(name)
    if path is None:
        raise ValueError(f"The saved file {name} was not found.")
    fc = pd.read_csv(path, parse_dates=["date"])
    start, end = fc["date"].min().date(), fc["date"].max().date()
    return {
        "forecasts": fc,
        "scoreboard": scoreboard(fc, benchmark="Naive"),
        "dm": dm_table(fc, DM_PAIRS, loss="squared"),
        "settings": {
            "evaluation window": f"{start} to {end} ({fc['date'].nunique()} days)",
            "horizon": h, "window": window, "re-estimated every": "1 day(s)",
            "source": f"saved file {name}",
        },
    }


def get_results(eval_pct, h, window):
    """Returns the results dictionary, from live mode or saved mode.
    Raises ValueError with a readable message if the settings are not possible."""
    if LIVE_MODE:
        return live_race(eval_pct / 100, h, window)
    # Saved mode only has the report settings.
    if eval_pct != REPORT_EVAL_PCT:
        raise ValueError(
            f"Only the report setting ({REPORT_EVAL_PCT}%) is available until "
            "gold_data.csv is added to the app folder. Move the slider back to "
            f"{REPORT_EVAL_PCT}%.")
    if window == "rolling" and h != 1:
        raise ValueError("The saved rolling-window forecasts only exist for h = 1.")
    return saved_race(h, window)


# --- The same three steps for the VOLATILITY race ----------------------------
@st.cache_data(show_spinner=False)
def live_vol_race(eval_share, h):
    """Runs the teammate's volatility race (GARCH re-fitted every day).
    About 30-60 seconds the first time for each setting; instant after that."""
    return run_volatility_race(load_data(), eval_share=eval_share, h=h)


@st.cache_data(show_spinner=False)
def saved_vol_race(h):
    """SAVED MODE: the teammate's saved GARCH forecasts, scored the same way."""
    name = f"volatility_forecasts_h{h}.csv"
    path = find_file(name)
    if path is None:
        raise ValueError(f"The saved file {name} was not found.")
    fc = pd.read_csv(path, parse_dates=["date"])
    return {
        "forecasts": fc,
        "scoreboard": scoreboard(fc, benchmark="Naive", losses=("RMSE", "QLIKE")),
        "dm": dm_table(fc, [("GARCH", "Naive")], loss="qlike"),
        "settings": {"horizon": h, "evaluation dates": fc["date"].nunique(),
                     "window": "expanding", "re-estimated every": "1 trading day",
                     "source": f"saved file {name}"},
    }


def get_vol_results(eval_pct, h):
    """Like get_results, but for the volatility race (expanding window only)."""
    if LIVE_MODE:
        return live_vol_race(eval_pct / 100, h)
    if eval_pct != REPORT_EVAL_PCT:
        raise ValueError(
            f"Only the report setting ({REPORT_EVAL_PCT}%) is available until "
            "gold_data.csv is added to the app folder. Move the slider back to "
            f"{REPORT_EVAL_PCT}%.")
    return saved_vol_race(h)


# =============================================================================
# 2. THE "GOLD RUSH" LOOK  (colours, fonts and the gold-themed verdicts)
# =============================================================================
# The colours themselves live in .streamlit/config.toml (dark background,
# gold buttons and sliders). The CSS below adds the gold headings.
GOLD_CSS = """
<style>
h1, h2, h3 { color: #E6B325 !important; }
h1 { text-shadow: 0 0 12px rgba(230, 179, 37, 0.35); }
.gold-banner {
    background: linear-gradient(90deg, #3A2C12, #5C4415);
    border-left: 6px solid #E6B325; border-radius: 6px;
    padding: 0.8rem 1.1rem; margin: 0.4rem 0 1rem 0; font-size: 1.15rem;
}
@keyframes gallop { from {left: 100%;} to {left: -60px;} }
.track { position: relative; height: 50px; overflow: hidden;
         border-bottom: 2px dashed #8C6A1F; }
.horse { position: absolute; font-size: 40px; animation: gallop 6s linear infinite; }
</style>
"""


def gold_verdicts(board):
    """Replaces the 'Beats benchmark?' column with the gold-rush wording.
    Only the words change: every number stays exactly the same."""
    board = board.copy()
    words = {"yes": "💰 Struck gold", "no": "🪨 Came up empty",
             "(benchmark)": "📍 (benchmark)"}
    board["Verdict"] = board.pop("Beats benchmark?").map(words)
    return board


def gold_dm(dm):
    """DM table with 4 decimals, and the verdict in gold-rush words:
    a significant win is real gold; a win that is not significant
    could just be fool's gold (luck)."""
    dm = dm.copy()
    for col in ["mean d", "DM stat", "p-value"]:
        dm[col] = dm[col].astype(float).round(4)
    verdicts = []
    for pair, row in dm.iterrows():
        model, bench = pair.split(" vs ")
        if row["p-value"] >= 0.05:
            verdicts.append("✨ Fool's gold? No significant difference")
        elif row["DM stat"] < 0:
            verdicts.append(f"💰 Real gold: {model} significantly better")
        else:
            verdicts.append(f"🪨 Came up empty: {bench} significantly better")
    dm["Verdict (5%)"] = verdicts
    return dm


def gold_banner(board, loss):
    """The headline above each scoreboard: who struck gold?"""
    rivals = board[board["Verdict"] != "📍 (benchmark)"]
    winners = rivals[rivals[f"{loss} ratio"] < 1]
    if len(winners) == 0:
        text = "🪨 <b>Nobody struck gold:</b> every model came up empty against the benchmark."
    else:
        best = winners[f"{loss} ratio"].idxmin()
        cut = (1 - winners.loc[best, f"{loss} ratio"]) * 100
        text = (f"💰 <b>{best} struck gold!</b> Its {loss} is {cut:.2f}% lower than "
                "the benchmark's. Check the test below to see if it's real gold.")
    st.markdown(f'<div class="gold-banner">{text}</div>', unsafe_allow_html=True)


def style_chart(fig, height):
    """Gold-rush look for every chart: dark background, gold grid lines."""
    fig.update_layout(height=height, hovermode="x unified",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#221B12",
                      font=dict(color="#F5E6C4"),
                      margin=dict(t=70),
                      legend=dict(orientation="h", x=1, xanchor="right",
                                  y=1.02, yanchor="bottom"))
    fig.update_xaxes(gridcolor="#3D3120")
    fig.update_yaxes(gridcolor="#3D3120", zerolinecolor="#8C6A1F")
    fig.update_annotations(font_color="#E6B325")
    return fig


# =============================================================================
# 3. THE PAGE ITSELF
# =============================================================================
st.set_page_config(page_title="Gold Rush: the forecasting horserace",
                   page_icon="💰", layout="wide")
st.markdown(GOLD_CSS, unsafe_allow_html=True)
st.title("💰 Gold Rush: the forecasting horserace, by D'Marco, Temi, John and Liam")

# A horse galloping across the top of the page (just for fun).
st.markdown('<div class="track"><span class="horse">🏇</span></div>',
            unsafe_allow_html=True)

st.markdown("Can any model **strike gold** by forecasting gold futures better than a "
            "simple benchmark? Every model is re-estimated each day using only the "
            "data it could have known then. Models that beat the benchmark "
            "**strike gold** 💰; the rest **come up empty** 🪨.")

if not LIVE_MODE:
    st.info("**Saved mode:** gold_data.csv is not in the app folder yet, so the app "
            "shows the saved forecasts for the report settings (30% evaluation window). "
            "Add gold_data.csv (and data.py) to unlock every setting.")

# --- Sidebar: the user's controls --------------------------------------------
st.sidebar.header("⛏️ Prospecting settings")

eval_pct = st.sidebar.slider(
    "Evaluation window (% of the sample)",
    min_value=10, max_value=40, value=REPORT_EVAL_PCT, step=5,
    help="The last part of the sample, used to score the forecasts. "
         "The first part is used to estimate the models. The report uses 30%.")

h = st.sidebar.radio(
    "Forecast horizon (trading days ahead)", options=[1, 5],
    help="h = 1 is required by the brief; h = 5 is the extra-credit horizon.")

window_label = st.sidebar.radio(
    "Estimation window",
    options=["Expanding (report)", "Rolling 500 days (robustness check)"],
    help="Expanding = all data up to the forecast day. "
         "Rolling = only the most recent 500 days.")
window = "expanding" if window_label.startswith("Expanding") else "rolling"

benchmark = st.sidebar.radio(
    "Mean race benchmark",
    options=["Naive", "Hist. mean"],
    format_func=lambda b: "Naive (zero forecast)" if b == "Naive" else "Historical mean",
    help="Mean race only. Ratios in the scoreboard are model loss / benchmark loss.")

is_report_setting = (eval_pct == REPORT_EVAL_PCT and window == "expanding")
if is_report_setting:
    st.sidebar.success("These are the report settings.")
else:
    st.sidebar.warning("Not the report settings: numbers will differ from the report.")

st.sidebar.markdown("---")
st.sidebar.caption("💰 Struck gold = ratio below 1 (beats the benchmark)  \n"
                   "🪨 Came up empty = ratio above 1  \n"
                   "✨ Fool's gold? = the DM test says the gap could be luck")

# --- The two races, in two tabs -----------------------------------------------
tab_mean, tab_vol = st.tabs(["⛏️ Mean race: digging for returns",
                             "🌋 Volatility race: measuring the risk (GARCH)"])

with tab_mean:
    # --- Get the results, without crashing if the settings are impossible ----
    try:
        with st.spinner("Panning for gold: re-estimating the models at every forecast "
                        "day (about 1 minute the first time, instant after that)..."):
            res = get_results(eval_pct, h, window)
    except ValueError as err:
        st.error(str(err))   # a friendly message instead of a crash
        res = None

    if res is not None:
        fc = res["forecasts"]
        st.caption(" | ".join(f"{k}: {v}" for k, v in res["settings"].items()))

        # One column per model, one row per day (easier for the charts).
        wide = fc.pivot(index="date", columns="model", values="forecast")
        actual = fc.groupby("date")["actual"].first().loc[wide.index]

        # --- Scoreboard -------------------------------------------------------
        st.subheader(f"🏆 The gold leaderboard (h = {h}, benchmark = {benchmark})")
        if benchmark == "Naive":
            board = res["scoreboard"]
        else:
            board = scoreboard(fc, benchmark=benchmark)
        board = gold_verdicts(board)
        gold_banner(board, "RMSE")
        st.write("A ratio **below 1** means the model beats the benchmark "
                 "(struck gold); **above 1** means it does worse (came up empty).")
        st.dataframe(board.round(4), width="stretch")   # 4 decimals, like the report

        # --- Diebold-Mariano tests -------------------------------------------
        st.subheader("🔍 The test: real gold or fool's gold? (Diebold-Mariano tests)")
        st.write("H0: both forecasts are equally accurate (squared-error loss). "
                 "**p < 0.05** = a significant difference, so it's real gold. "
                 "DM stat < 0 = the first model has the smaller loss.")
        st.dataframe(gold_dm(res["dm"]), width="stretch")
        if h == 5:
            st.warning("**At h = 5, ignore the 'AR(1) vs Hist. mean' result.** At this "
                       "horizon the AR(1) forecast has converged to the historical mean "
                       "(mean loss difference about 0), so the test is not meaningful "
                       "even if it shows p < 0.05.")

        # --- Chart 1: forecasts against actual returns ------------------------
        st.subheader("📈 Forecasts against actual gold returns")
        st.write("The forecasts are tiny compared with the actual moves "
                 "(about ±0.3% against ±5%), so they get their own panel and scale.")
        models_to_plot = st.multiselect("Models to show", MODELS, default=MODELS)

        fig1 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                             row_heights=[0.45, 0.55],
                             subplot_titles=["Actual daily gold return (%)", "Forecasts (%)"])
        fig1.add_trace(go.Scatter(x=actual.index, y=actual, name="Actual",
                                  line=dict(color=COLOURS["Actual"], width=1)),
                       row=1, col=1)
        for model in models_to_plot:
            fig1.add_trace(go.Scatter(x=wide.index, y=wide[model], name=model,
                                      line=dict(color=COLOURS[model], width=1.5)),
                           row=2, col=1)
        st.plotly_chart(style_chart(fig1, 560), width="stretch")

        # --- Chart 2: cumulative loss differentials ----------------------------
        st.subheader("⛏️ Who's ahead in the gold rush?")
        st.write(f"Running total of (**{benchmark}**'s squared error minus the model's "
                 "squared error). **Rising = the model is digging up gold against the "
                 "benchmark; above zero = ahead so far.**")
        bench_loss = loss_series(actual, wide[benchmark])
        fig2 = go.Figure()
        for model in MODELS:
            if model == benchmark:
                continue   # the benchmark against itself is always zero
            cumulative = (bench_loss - loss_series(actual, wide[model])).cumsum()
            fig2.add_trace(go.Scatter(x=wide.index, y=cumulative, name=model,
                                      line=dict(color=COLOURS[model], width=2)))
        fig2.add_hline(y=0, line_dash="dash", line_color="#8C6A1F")
        fig2.update_layout(xaxis_title="Date",
                           yaxis_title="Cumulative loss difference (%²)")
        st.plotly_chart(style_chart(fig2, 420), width="stretch")

        # --- Raw data, hidden unless the user opens it ------------------------
        with st.expander("Show the forecasts table"):
            table = wide[MODELS].copy()
            table.insert(0, "actual", actual)
            st.dataframe(table, width="stretch")

with tab_vol:
    # ==========================================================================
    # The volatility race: GARCH(1,1) against the naive (historical) variance.
    # Same evaluation window and horizon as the mean race (from the sidebar).
    # ==========================================================================
    if window == "rolling":
        st.info("The volatility race always uses an expanding window, "
                "so the 'Estimation window' setting does not change this tab.")
    try:
        with st.spinner("Panning for gold: re-fitting GARCH at every forecast day "
                        "(about a minute the first time, instant after that)..."):
            vres = get_vol_results(eval_pct, h)
    except (ValueError, RuntimeError) as err:
        # ValueError = impossible settings; RuntimeError = GARCH did not converge
        st.error(str(err))   # a friendly message instead of a crash
        vres = None

    if vres is not None:
        vfc = vres["forecasts"]
        st.caption(" | ".join(f"{k}: {v}" for k, v in vres["settings"].items()))
        st.write("Here we forecast the **variance** of the gold return (in %²), i.e. "
                 "how rough the ground will be. The 'actual' value is the squared "
                 "return, a noisy proxy for the true variance. **Naive** = the "
                 "variance of all returns so far.")

        # One column per model, one row per day.
        vwide = vfc.pivot(index="date", columns="model", values="forecast")
        proxy = vfc.groupby("date")["actual"].first().loc[vwide.index]

        # --- Scoreboard -------------------------------------------------------
        st.subheader(f"🏆 The gold leaderboard (h = {h}, benchmark = Naive variance)")
        vboard = gold_verdicts(vres["scoreboard"])
        gold_banner(vboard, "QLIKE")
        st.write("A ratio **below 1** means GARCH beats the naive variance (struck gold). "
                 "QLIKE is the main loss for variance forecasts (0 = perfect); "
                 "days with a return of exactly 0 are skipped in QLIKE.")
        st.dataframe(vboard.round(4), width="stretch")

        # --- Diebold-Mariano test --------------------------------------------
        st.subheader("🔍 The test: real gold or fool's gold? (Diebold-Mariano test)")
        st.write("H0: both variance forecasts are equally accurate (QLIKE loss). "
                 "**p < 0.05** = a significant difference, so it's real gold.")
        st.dataframe(gold_dm(vres["dm"]), width="stretch")

        # --- Chart 1: variance forecasts against squared returns --------------
        st.subheader("📈 Variance forecasts against squared returns")
        st.write("The squared returns jump around a lot, so the forecasts get "
                 "their own panel and scale.")
        fig3 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                             row_heights=[0.45, 0.55],
                             subplot_titles=["Squared daily gold return (%²)",
                                             "Variance forecasts (%²)"])
        fig3.add_trace(go.Scatter(x=proxy.index, y=proxy, name="Squared return",
                                  line=dict(color=COLOURS["Actual"], width=1)),
                       row=1, col=1)
        for model in ["GARCH", "Naive"]:
            fig3.add_trace(go.Scatter(x=vwide.index, y=vwide[model], name=model,
                                      line=dict(color=COLOURS[model], width=1.5)),
                           row=2, col=1)
        st.plotly_chart(style_chart(fig3, 560), width="stretch")

        # --- Chart 2: cumulative QLIKE loss differential ----------------------
        st.subheader("⛏️ Who's ahead in the gold rush?")
        st.write("Running total of (Naive's QLIKE loss minus GARCH's QLIKE loss). "
                 "**Rising = GARCH is digging up gold against the naive variance; "
                 "above zero = ahead so far.**")
        vcum = (loss_series(proxy, vwide["Naive"], loss="qlike")
                - loss_series(proxy, vwide["GARCH"], loss="qlike")).cumsum()
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(x=vwide.index, y=vcum, name="GARCH",
                                  line=dict(color=COLOURS["GARCH"], width=2)))
        fig4.add_hline(y=0, line_dash="dash", line_color="#8C6A1F")
        fig4.update_layout(xaxis_title="Date", yaxis_title="Cumulative QLIKE difference")
        st.plotly_chart(style_chart(fig4, 420), width="stretch")

        # --- Raw data ---------------------------------------------------------
        with st.expander("Show the variance forecasts table"):
            vtable = vwide[["GARCH", "Naive"]].copy()
            vtable.insert(0, "squared return", proxy)
            st.dataframe(vtable, width="stretch")

"""
plots.py - Figures for the mean race (report Section 5 and the app).

Reads forecasts_h1.csv and forecasts_h5.csv (made by models.py) and saves
PNG charts into the figures/ folder:

    python3 plots.py
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from evaluation import loss_series

# Fixed colour per model, so every chart uses the same colour for the same model.
# The benchmark is grey because it is the neutral reference line.
COLOURS = {
    "OLS": "#257de0",         # blue
    "AR(1)": "#f47230",       # orange
    "Hist. mean": "#00b894",  # aqua
    "Naive": "#8a8a8a",       # grey
}
MODELS = ["OLS", "AR(1)", "Hist. mean"]   # the ones compared with the benchmark

# A clean, quiet style: light grid, no top/right borders
plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "axes.edgecolor": "#9c9c9c",
    "axes.titleweight": "bold",
    "legend.frameon": False,
})


def load(h):
    fc = pd.read_csv(f"forecasts_h{h}.csv", parse_dates=["date"])
    wide = fc.pivot(index="date", columns="model", values="forecast")
    actual = fc.groupby("date")["actual"].first().loc[wide.index]
    return wide, actual


def plot_forecasts(wide, actual, h, folder):
    """
    Chart 1: forecasts against realised returns.
    Two panels with their own y-scales, because the forecasts (about +-0.3%)
    are tiny next to the actual moves (about +-5%) and would be a flat line
    if drawn on the same scale.
    """
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                      gridspec_kw={"height_ratios": [1, 1]})

    top.plot(actual.index, actual, color="#8a8a8a", linewidth=0.7)
    top.set_title("Realised daily gold return (%)", loc="left", fontsize=10)

    widths = {"OLS": 0.9, "AR(1)": 1.4, "Hist. mean": 1.8}
    for m in ["OLS", "AR(1)", "Hist. mean"]:   # OLS first so the others sit on top
        bottom.plot(wide.index, wide[m], color=COLOURS[m], linewidth=widths[m], label=m)
    bottom.axhline(0, color=COLOURS["Naive"], linewidth=1.2, linestyle="--",
                   label="Naive (0%)")
    bottom.set_title(f"Forecasts, h = {h} (%) - note the much smaller scale",
                     loc="left", fontsize=10)
    bottom.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=4, fontsize=9)

    fig.suptitle(f"Gold returns vs out-of-sample forecasts, h = {h}, "
                 f"{actual.index[0]:%b %Y} - {actual.index[-1]:%b %Y}",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    path = f"{folder}/fig_mean_forecasts_h{h}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_cumulative_loss(wide, actual, h, folder):
    """
    Chart 2: "who is winning as time goes by".
    For each model: running total of (benchmark's squared error - model's squared error).
        rising line  -> the model is gaining on the zero forecast
        falling line -> the model is losing ground
        above zero at the end -> the model beat the benchmark overall
    """
    loss_naive = loss_series(actual, wide["Naive"])

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.axhline(0, color="#4d4d4d", linewidth=1)

    # Small vertical nudges so end labels of near-identical lines do not overlap
    nudge = {"OLS": 0, "AR(1)": 7, "Hist. mean": -7}
    for m in MODELS:
        cum = (loss_naive - loss_series(actual, wide[m])).cumsum()
        cum = pd.Series(cum, index=wide.index)
        # Hist. mean is dashed and drawn on top, so it stays visible where it
        # overlaps AR(1) (at h = 5 the two are practically the same line)
        dashed = m == "Hist. mean"
        ax.plot(cum.index, cum, color=COLOURS[m], linewidth=1.6 if dashed else 2,
                linestyle="--" if dashed else "-", label=m, zorder=3 if dashed else 2)
        # Direct label at the end of each line, so colour is not the only cue
        ax.annotate(f" {m}", (cum.index[-1], cum.iloc[-1]), va="center",
                    xytext=(2, nudge[m]), textcoords="offset points",
                    fontsize=9, color="#333333")

    ax.set_ylabel("Cumulative squared-error\nadvantage over zero forecast")
    ax.legend(loc="upper left", ncol=3)
    ax.set_title(f"Cumulative squared-error difference vs the zero forecast, h = {h}",
                 loc="left")
    ax.text(0.0, -0.16, "Above 0 = the model has made smaller total errors than "
            "forecasting 0%. Falling = losing ground.",
            transform=ax.transAxes, fontsize=8.5, color="#666666")
    ax.margins(x=0.08)
    fig.tight_layout()
    path = f"{folder}/fig_mean_cumloss_h{h}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    folder = "figures"
    os.makedirs(folder, exist_ok=True)

    for h in [1, 5]:
        if not os.path.exists(f"forecasts_h{h}.csv"):
            print(f"forecasts_h{h}.csv not found - run models.py first.")
            continue
        wide, actual = load(h)
        print("Saved", plot_forecasts(wide, actual, h, folder))
        print("Saved", plot_cumulative_loss(wide, actual, h, folder))

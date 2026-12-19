import pandas as pd
from arch import arch_model

from evaluation import dm_table, scoreboard
from models import split_point


def run_volatility_race(df, eval_share=0.30, h=1):
    """Compare GARCH(1,1) with expanding historical variance."""
    if h not in (1, 5):
        raise ValueError("Choose a horizon of 1 or 5 trading days.")
    if not 0 < eval_share < 1:
        raise ValueError("The evaluation share must be between 0 and 1.")

    returns = df["gold_ret"].copy()
    returns.index = pd.to_datetime(returns.index, format="%d/%m/%Y")
    if not returns.index.is_monotonic_increasing or not returns.index.is_unique:
        raise ValueError("The returns must have unique dates in chronological order.")

    split = split_point(df, eval_share)
    evaluation_days = len(returns) - split
    if evaluation_days < 250:
        raise ValueError("The evaluation window needs at least 250 trading days.")
    if split - h + 1 < 250:
        raise ValueError("The first forecast needs at least 250 training days.")

    rows = []
    for target in range(split, len(returns)):
        train = returns.iloc[:target - h + 1]
        date = returns.index[target]
        actual = returns.iloc[target] ** 2

        model = arch_model(train, vol="GARCH", p=1, q=1, dist="t")
        fit = model.fit(disp="off")
        if fit.convergence_flag != 0:
            raise RuntimeError(f"GARCH failed to converge for {date:%d %B %Y}")

        variance = fit.forecast(horizon=h).variance.iloc[-1, h - 1]
        rows.append((date, actual, "GARCH", variance, h))
        rows.append((date, actual, "Naive", train.var(), h))

    forecasts = pd.DataFrame(
        rows, columns=["date", "actual", "model", "forecast", "horizon"]
    )
    pairs = [("GARCH", "Naive")]

    return {
        "forecasts": forecasts,
        "scoreboard": scoreboard(forecasts, benchmark="Naive", losses=("RMSE", "QLIKE")),
        "dm": dm_table(forecasts, pairs, loss="qlike"),
        "settings": {
            "horizon": h,
            "evaluation share": eval_share,
            "evaluation dates": evaluation_days,
            "window": "expanding",
            "re-estimated every": "1 trading day",
        },
    }

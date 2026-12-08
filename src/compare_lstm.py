"""Compare the hourly LSTM with the daily models on the 2024 test year.

Reads the test predictions written by train_evaluate.py and train_lstm.py,
keeps the days where every model has a forecast, and scores them the same way.

Usage:
    python src/compare_lstm.py
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from make_figures import COLORS, NAMES, OBS, PERSIST, TEXT, TEXT2  # same style

ROOT = Path(__file__).resolve().parents[1]
PROC, RES, FIG = ROOT / "data" / "processed", ROOT / "results", ROOT / "figures"
MODELS = ["persistence", "ridge", "gbm", "mlp", "lstm"]
COLORS = {**COLORS, "lstm": "#6a4ce2"}
NAMES = {**NAMES, "lstm": "LSTM (hourly input)"}


def score(y, yhat, ypers):
    mse = np.mean((y - yhat) ** 2)
    return {"n": len(y), "RMSE": np.sqrt(mse),
            "skill_vs_persistence": 1 - mse / np.mean((y - ypers) ** 2)}


def main():
    rows, merged = [], {}
    for h in (1, 2, 3):
        d = pd.read_csv(RES / f"test_predictions_h{h}.csv", index_col=0, parse_dates=True)
        l = pd.read_csv(RES / f"lstm_test_predictions_h{h}.csv", index_col=0, parse_dates=True)
        m = d.join(l["lstm"], how="inner").dropna(subset=["obs", "lstm"])
        # Check that both files score the same observed values.
        assert np.allclose(m["obs"], l.loc[m.index, "obs"]), "targets differ"
        merged[h] = m
        for subset, mask in [("all", np.ones(len(m), bool)), ("storm", m["storm"].to_numpy(bool)),
                             ("quiet", ~m["storm"].to_numpy(bool))]:
            p = m[mask]
            for mod in MODELS:
                rows.append({"horizon_days": h, "subset": subset, "model": mod,
                             **score(p["obs"].to_numpy(), p[mod].to_numpy(), p["persistence"].to_numpy())})
    res = pd.DataFrame(rows)
    res.to_csv(RES / "metrics_with_lstm.csv", index=False)

    with open(RES / "metrics_with_lstm.md", "w") as f:
        for subset in ["all", "storm", "quiet"]:
            t = res[res.subset == subset]
            n = t.groupby("horizon_days")["n"].first().to_dict()
            piv = t.pivot(index="model", columns="horizon_days", values=["RMSE", "skill_vs_persistence"])
            f.write(f"### Test 2024, {subset} days (n = {n})\n\n{piv.loc[MODELS].round(3).to_markdown()}\n\n")
    print((RES / "metrics_with_lstm.md").read_text())

    # Figure: skill by horizon with the LSTM added.
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), sharey=True)
    show = ["ridge", "gbm", "mlp", "lstm"]
    w, x = 0.2, np.arange(3)
    for ax, (sub, title) in zip(axes, [("all", "All days"), ("quiet", "Quiet days"), ("storm", "Storm windows")]):
        for i, mod in enumerate(show):
            v = res[(res.subset == sub) & (res.model == mod)].sort_values("horizon_days")["skill_vs_persistence"]
            ax.bar(x + (i - 1.5) * w, v, w * 0.92, color=COLORS[mod], label=NAMES[mod])
        ax.axhline(0, color=TEXT, lw=0.8)
        ax.set_xticks(x, ["1 day", "2 days", "3 days"])
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Skill vs persistence\n(1 - MSE / MSE_persistence)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Above 0 = better than 'tomorrow equals today'. Test year 2024.",
                 x=0.06, ha="left", fontsize=9, color=TEXT2, y=1.0)
    fig.savefig(FIG / "fig6_skill_with_lstm.png")
    plt.close(fig)

    # Figure: May 2024 storm with the LSTM added.
    daily = pd.read_csv(PROC / "daily.csv", index_col=0, parse_dates=True)
    q = merged[1].copy()
    q.index = q.index + pd.Timedelta(days=1)          # date of the forecast day
    q, d = q.loc["2024-05-01":"2024-05-31"], daily.loc["2024-05-01":"2024-05-31"]
    # Reindex to every day so missing days break the lines instead of being bridged.
    q = q.reindex(pd.date_range("2024-05-01", "2024-05-31", freq="D"))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1], "hspace": 0.12})
    a1.plot(q.index, q["obs"], color=OBS, lw=1.8, marker="o", ms=4, label="Observed")
    a1.plot(q.index, q["persistence"], color=PERSIST, ls="--", label=NAMES["persistence"])
    a1.plot(q.index, q["gbm"], color=COLORS["gbm"], marker="o", ms=3, label=NAMES["gbm"])
    a1.plot(q.index, q["lstm"], color=COLORS["lstm"], marker="o", ms=3, label=NAMES["lstm"])
    a1.set_ylabel("log10 >2 MeV flux")
    a1.set_title("May 2024 superstorm: 1-day-ahead forecasts, gradient boosting vs LSTM")
    a1.legend(loc="upper left", fontsize=9)
    a2.bar(d.index, d["Dst_min"], color=TEXT2, width=0.7)
    a2.set_ylabel("daily min Dst (nT)")
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.savefig(FIG / "fig7_may2024_lstm.png")
    plt.close(fig)
    print("Figures written.")


if __name__ == "__main__":
    main()

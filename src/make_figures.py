"""Make the figures for the README from the processed data and results.

Usage:
    python src/make_figures.py
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC, RES, FIG = ROOT / "data" / "processed", ROOT / "results", ROOT / "figures"

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
OBS = TEXT
PERSIST = "#9c9c9c"
COLORS = {"gbm": "#257de0", "mlp": "#f47230", "ridge": "#00b894"}
NAMES = {"persistence": "Persistence", "ridge": "Ridge regression",
         "gbm": "Gradient boosting", "mlp": "Neural network (MLP)"}
STORM_FILL = "#f2f2f2"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 1.4,
    "savefig.dpi": 160, "savefig.bbox": "tight",
})


def shade_storms(ax, storm_mask):
    """Shade runs of storm days."""
    s = storm_mask.astype(bool)
    starts = s.index[s & ~s.shift(1, fill_value=False)]
    ends = s.index[s & ~s.shift(-1, fill_value=False)]
    for a, b in zip(starts, ends):
        ax.axvspan(a - pd.Timedelta(hours=12), b + pd.Timedelta(hours=12),
                   color=STORM_FILL, zorder=0, lw=0)


def fig_overview(daily):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1], "hspace": 0.12})
    a1.plot(daily.index, daily["logF"], color="#257de0", lw=0.9)
    a1.set_ylabel("log10 flux\n(e⁻ cm⁻² s⁻¹ sr⁻¹)")
    a1.set_title("GOES-16 >2 MeV electron flux, daily mean, 2018-2024")
    a2.plot(daily.index, daily["Dst_min"], color=TEXT2, lw=0.8)
    a2.axhline(-50, color=TEXT, lw=0.8, ls="--")
    a2.text(daily.index[5], -70, "storm threshold, Dst = -50 nT", color=TEXT, fontsize=8, va="top")
    a2.set_ylabel("daily min Dst (nT)")
    a1.axvspan(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-31"), color="#f2f2f2", zorder=0)
    a1.axvspan(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31"), color="#e6e6e6", zorder=0)
    ymax = daily["logF"].max()
    for x, lab in [("2020-07-01", "train 2018-2022"), ("2023-07-01", "validation"), ("2024-07-01", "test")]:
        a1.text(pd.Timestamp(x), ymax + 0.05, lab, ha="center", color=TEXT2, fontsize=8)
    a1.set_ylim(top=ymax + 0.3)
    fig.savefig(FIG / "fig1_overview.png")
    plt.close(fig)


def fig_test_year(p):
    fig, ax = plt.subplots(figsize=(11, 4))
    shade_storms(ax, p["storm"])
    ax.plot(p.index, p["obs"], color=OBS, lw=1.6, label="Observed")
    ax.plot(p.index, p["persistence"], color=PERSIST, lw=1.0, ls="--", label=NAMES["persistence"])
    ax.plot(p.index, p["gbm"], color=COLORS["gbm"], lw=1.2, label=NAMES["gbm"])
    ax.plot(p.index, p["mlp"], color=COLORS["mlp"], lw=1.0, label=NAMES["mlp"])
    ax.set_ylabel("log10 >2 MeV flux")
    ax.set_title("Test year 2024: 1-day-ahead forecasts (gray bands: storm windows, Dst ≤ -50 nT)")
    ax.legend(ncol=4, loc="upper left", fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.savefig(FIG / "fig2_test2024_1day.png")
    plt.close(fig)


def fig_may_storm(p, daily):
    lo, hi = "2024-05-01", "2024-05-31"
    q, d = p.loc[lo:hi], daily.loc[lo:hi]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1], "hspace": 0.12})
    a1.plot(q.index, q["obs"], color=OBS, lw=1.8, marker="o", ms=4, label="Observed")
    a1.plot(q.index, q["persistence"], color=PERSIST, ls="--", label=NAMES["persistence"])
    a1.plot(q.index, q["gbm"], color=COLORS["gbm"], marker="o", ms=3, label=NAMES["gbm"])
    a1.plot(q.index, q["mlp"], color=COLORS["mlp"], marker="o", ms=3, label=NAMES["mlp"])
    a1.set_ylabel("log10 >2 MeV flux")
    a1.set_title("May 2024 superstorm: 1-day-ahead forecasts")
    a1.legend(loc="upper left", fontsize=9)
    a2.bar(d.index, d["Dst_min"], color=TEXT2, width=0.7)
    a2.set_ylabel("daily min Dst (nT)")
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.savefig(FIG / "fig3_may2024_storm.png")
    plt.close(fig)


def fig_skill(m):
    models = ["ridge", "gbm", "mlp"]
    subsets = [("all", "All days"), ("quiet", "Quiet days"), ("storm", "Storm windows")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    x = np.arange(3)
    w = 0.26
    for ax, (sub, title) in zip(axes, subsets):
        for i, mod in enumerate(models):
            v = m[(m.subset == sub) & (m.model == mod)].sort_values("horizon_days")["skill_vs_persistence"]
            ax.bar(x + (i - 1) * w, v, w * 0.92, color=COLORS[mod], label=NAMES[mod])
        ax.axhline(0, color=TEXT, lw=0.8)
        ax.set_xticks(x, ["1 day", "2 days", "3 days"])
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Skill vs persistence\n(1 - MSE / MSE_persistence)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Above 0 = better than 'tomorrow equals today'. Test year 2024.",
                 x=0.06, ha="left", fontsize=9, color=TEXT2, y=1.0)
    fig.savefig(FIG / "fig4_skill.png")
    plt.close(fig)


def fig_importance(imp):
    top = imp.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(top.index, top.values, color=COLORS["gbm"], height=0.6)
    ax.set_xlabel("Increase in test MSE when the feature is shuffled")
    ax.set_title("What the gradient boosting model uses (1 day ahead)")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "fig5_feature_importance.png")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    daily = pd.read_csv(PROC / "daily.csv", index_col=0, parse_dates=True)
    p1 = pd.read_csv(RES / "test_predictions_h1.csv", index_col=0, parse_dates=True)
    m = pd.read_csv(RES / "metrics.csv")
    imp = pd.read_csv(RES / "feature_importance_gbm_h1.csv", index_col=0)["importance"]
    # Predictions are indexed by the issue day; shift to the day they forecast.
    p1.index = p1.index + pd.Timedelta(days=1)
    fig_overview(daily)
    fig_test_year(p1)
    fig_may_storm(p1, daily)
    fig_skill(m)
    fig_importance(imp)
    print("Figures written to", FIG)


if __name__ == "__main__":
    main()

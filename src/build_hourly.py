"""Build the hourly table used by the LSTM.

Each row is one hour with:
  - log10 >2 MeV flux and three lower-energy seed channels (GOES-16)
  - solar wind and geomagnetic indices (OMNI)
  - the hour of day as sin/cos, because the flux at geostationary orbit
    changes with local time (GOES-16 sits at 75.2 W, local time = UT - 5 h)

Targets, for a forecast issued at the end of hour t:
  mean log10 flux over hours t+1..t+24, t+25..t+48 and t+49..t+72.
For a forecast issued at 23:00 UT these are exactly the daily means of the
next three days, the same targets as in train_evaluate.py.

Usage:
    python src/build_hourly.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
SEED_CHANNELS = ["E5", "E7", "E8"]


def main():
    parts = sorted((PROC / "goes_daily_parts").glob("*.csv"))
    goes = pd.concat(pd.read_csv(p, index_col="time", parse_dates=True) for p in parts)
    goes = goes[~goes.index.duplicated()].sort_index()

    cols = {"e_gt2MeV": "logF"}
    for ch in SEED_CHANNELS:
        cols[next(c for c in goes.columns if c.startswith(f"e_diff_{ch}_"))] = f"logF_{ch}"
    g = goes[list(cols)].rename(columns=cols)
    g = np.log10(g.where(g > 0))

    omni = pd.read_csv(PROC / "omni_hourly.csv", index_col="time", parse_dates=True)
    full = pd.date_range("2018-01-01", "2024-12-31 23:00", freq="1h", name="time")
    df = g.reindex(full).join(omni.reindex(full))

    df["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)

    # Targets come from the measured flux only, before any gap filling.
    # Mean flux over the last 24 hours: the "today" value the forecast starts from.
    mean24 = df["logF"].rolling(24, min_periods=18).mean()
    df["logF_24h"] = mean24
    for h in (1, 2, 3):
        # Mean of hours t+24(h-1)+1 .. t+24h.
        df[f"target_h{h}"] = mean24.shift(-24 * h)

    # Fill short gaps in the inputs only (up to 6 hours). Longer gaps stay
    # missing, and any input window that still has a gap is skipped.
    inputs = [c for c in df.columns if not c.startswith("target_") and c != "logF_24h"]
    df[inputs] = df[inputs].ffill(limit=6)

    df.to_csv(PROC / "hourly.csv")
    print(f"Hourly table: {df.shape}, {df.index.min()} to {df.index.max()}")
    print(df[["logF", "V_sw", "Dst", "target_h1"]].describe().round(2))


if __name__ == "__main__":
    main()

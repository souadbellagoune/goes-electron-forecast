"""Merge GOES electron flux and OMNI data into one daily table with features.

Target: daily mean of log10(>2 MeV electron flux) at GOES-16 (geostationary orbit),
forecast 1, 2 and 3 days ahead.

Features describe the current day and the days before it:
  - electron flux history (>2 MeV and lower-energy "seed" channels)
  - solar wind driving (speed, density, pressure, Bz)
  - geomagnetic activity (Kp, Dst, AE)

Usage:
    python src/build_dataset.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
HORIZONS = [1, 2, 3]
SEED_CHANNELS = ["E5", "E7", "E8"]   # ~380 keV, ~900 keV, ~1.5 MeV


def load_goes_hourly():
    parts = sorted((PROC / "goes_daily_parts").glob("*.csv"))
    df = pd.concat((pd.read_csv(p, index_col="time", parse_dates=True) for p in parts))
    df = df[~df.index.duplicated()].sort_index()
    return df


def to_daily(goes, omni):
    g = goes.copy()
    keep = {"e_gt2MeV": "logF"}
    for ch in SEED_CHANNELS:
        col = next(c for c in g.columns if c.startswith(f"e_diff_{ch}_"))
        keep[col] = f"logF_{ch}"
    g = np.log10(g[list(keep)].where(g[list(keep)] > 0)).rename(columns=keep)
    gd = g.resample("1D").mean()
    gd["n_hours"] = g["logF"].resample("1D").count()

    od = pd.DataFrame({
        "V_mean": omni["V_sw"].resample("1D").mean(),
        "V_max": omni["V_sw"].resample("1D").max(),
        "Np_mean": omni["Np"].resample("1D").mean(),
        "Pdyn_max": omni["P_dyn"].resample("1D").max(),
        "Bz_min": omni["Bz_gsm"].resample("1D").min(),
        "Bs_mean": omni["Bz_gsm"].clip(upper=0).abs().resample("1D").mean(),
        "Kp_max": omni["Kp"].resample("1D").max(),
        "Kp_sum": omni["Kp"].resample("3h").first().resample("1D").sum(),
        "Dst_min": omni["Dst"].resample("1D").min(),
        "AE_mean": omni["AE"].resample("1D").mean(),
    })
    return gd.join(od, how="inner")


def add_features(d):
    out = pd.DataFrame(index=d.index)
    # Flux history: today and the 3 days before.
    for lag in range(0, 4):
        out[f"logF_lag{lag}"] = d["logF"].shift(lag)
    out["logF_trend"] = d["logF"] - d["logF"].shift(1)
    out["logF_27d_ago"] = d["logF"].shift(26)  # solar rotation recurrence
    for ch in SEED_CHANNELS:
        out[f"logF_{ch}_lag0"] = d[f"logF_{ch}"]
        out[f"logF_{ch}_lag1"] = d[f"logF_{ch}"].shift(1)
    # Driving and activity: today and yesterday.
    drivers = ["V_mean", "V_max", "Np_mean", "Pdyn_max", "Bz_min", "Bs_mean",
               "Kp_max", "Kp_sum", "Dst_min", "AE_mean"]
    for c in drivers:
        out[f"{c}_lag0"] = d[c]
        out[f"{c}_lag1"] = d[c].shift(1)
    out["V_mean_3d"] = d["V_mean"].rolling(3).mean()
    out["AE_mean_3d"] = d["AE_mean"].rolling(3).mean()
    # Targets: flux h days ahead.
    for h in HORIZONS:
        out[f"target_h{h}"] = d["logF"].shift(-h)
        # Storm flag for the forecast window (today .. target day).
        out[f"storm_h{h}"] = (d["Dst_min"].rolling(h + 1).min().shift(-h) <= -50)
    out["Dst_min_today"] = d["Dst_min"]
    return out


def main():
    goes = load_goes_hourly()
    omni = pd.read_csv(PROC / "omni_hourly.csv", index_col="time", parse_dates=True)
    daily = to_daily(goes, omni)
    # Require at least 18 valid hours of GOES data for a day to count.
    daily.loc[daily["n_hours"] < 18, ["logF"] + [f"logF_{c}" for c in SEED_CHANNELS]] = np.nan
    daily.to_csv(PROC / "daily.csv")
    feats = add_features(daily)
    feats.to_csv(PROC / "features.csv")
    print(f"GOES hourly rows: {len(goes)}  ({goes.index.min()} to {goes.index.max()})")
    print(f"Daily rows: {len(daily)}, days with valid flux: {daily['logF'].notna().sum()}")
    print(f"Feature table: {feats.shape}")


if __name__ == "__main__":
    main()

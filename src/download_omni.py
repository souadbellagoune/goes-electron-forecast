"""Download hourly OMNI2 solar wind and geomagnetic index data from NASA SPDF.

Source: https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/
Format: https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text

Usage:
    python src/download_omni.py 2018 2024
"""

import argparse
import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "omni_hourly.csv"

# (word number in omni2.text, our column name, fill value)
COLUMNS = [
    (9, "B_mag", 999.9),        # IMF magnitude, nT
    (17, "Bz_gsm", 999.9),      # IMF Bz in GSM, nT
    (24, "Np", 999.9),          # proton density, cm^-3
    (25, "V_sw", 9999.0),       # solar wind speed, km/s
    (29, "P_dyn", 99.99),       # dynamic pressure, nPa
    (39, "Kp10", 99),           # Kp x 10
    (41, "Dst", 99999),         # Dst, nT
    (42, "AE", 9999),           # AE, nT
]


def read_year(year):
    url = f"{BASE}omni2_{year}.dat"
    text = urllib.request.urlopen(url, timeout=120).read().decode()
    raw = pd.read_csv(io.StringIO(text), sep=r"\s+", header=None)
    t = (pd.to_datetime(raw[0].astype(str), format="%Y")
         + pd.to_timedelta(raw[1] - 1, unit="D")
         + pd.to_timedelta(raw[2], unit="h"))
    df = pd.DataFrame(index=pd.DatetimeIndex(t, name="time"))
    for word, name, fill in COLUMNS:
        col = raw[word - 1].astype(float)
        df[name] = col.where(~np.isclose(col, fill)).to_numpy()
    df["Kp"] = df.pop("Kp10") / 10.0
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("first_year", type=int)
    p.add_argument("last_year", type=int)
    a = p.parse_args()
    frames = []
    for y in range(a.first_year, a.last_year + 1):
        print("OMNI", y, flush=True)
        frames.append(read_year(y))
    df = pd.concat(frames)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT)
    print(f"Saved {len(df)} hours to {OUT}")
    print(df.describe().T[["count", "mean", "min", "max"]])


if __name__ == "__main__":
    main()

"""Download GOES-16 MPS-HI electron data and reduce it to hourly values.

Source: NOAA NCEI, GOES-R SEISS MPS-HI Level 2, 5-minute averages
https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes16/l2/data/mpsh-l2-avg5m/

Each daily NetCDF file (~0.8 MB) holds 288 five-minute records for 5 telescopes.
We keep:
  - the >2 MeV integral electron flux (channel E11)
  - the differential electron flux in all 10 channels (E1-E10)
For each, we take the median across the 5 telescopes, then the hourly median.
The raw file is deleted after processing to save disk space.

Usage:
    python src/download_goes.py 2019-01-01 2024-12-31
"""

import argparse
import re
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

BASE = ("https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/"
        "goes/goes16/l2/data/mpsh-l2-avg5m/")
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DAILY = ROOT / "data" / "processed" / "goes_daily_parts"
EPOCH = pd.Timestamp("2000-01-01 12:00:00")
FILL_LIMIT = -1e30  # NetCDF fill values are large negative numbers

_listing_cache = {}


def list_month(year, month):
    """Return {day: filename} for one month of the archive."""
    key = (year, month)
    if key not in _listing_cache:
        url = f"{BASE}{year}/{month:02d}/"
        html = urllib.request.urlopen(url, timeout=60).read().decode()
        files = re.findall(r'href="(sci_mpsh-l2-avg5m_g16_d(\d{8})_v[\d-]+\.nc)"', html)
        # If several versions exist for a day, keep the last (highest) one.
        _listing_cache[key] = {d: f for f, d in sorted(files)}
    return _listing_cache[key]


def clean(arr):
    arr = np.ma.filled(arr.astype(float), np.nan)
    arr[(arr < 0) | (arr < FILL_LIMIT)] = np.nan
    return arr


def process_day(day):
    out = DAILY / f"{day:%Y%m%d}.csv"
    if out.exists():
        return "skip"
    try:
        fname = list_month(day.year, day.month).get(f"{day:%Y%m%d}")
    except Exception as e:  # listing failed
        return f"list-error {day}: {e}"
    if fname is None:
        return f"missing {day}"
    path = RAW / fname
    url = f"{BASE}{day.year}/{day.month:02d}/{fname}"
    for attempt in range(4):
        try:
            urllib.request.urlretrieve(url, path)
            break
        except Exception as e:
            if attempt == 3:
                return f"download-error {day}: {e}"
    try:
        with netCDF4.Dataset(path) as d:
            # The time variable was renamed from L2_SciData_TimeStamp to time in
            # the v2 files (from 27 April 2022).
            tvar = "L2_SciData_TimeStamp" if "L2_SciData_TimeStamp" in d.variables else "time"
            t = EPOCH + pd.to_timedelta(d[tvar][:], unit="s")
            e_int = clean(d["AvgIntElectronFlux"][:])          # (time, 5)
            e_diff = clean(d["AvgDiffElectronFlux"][:])        # (time, 5, 10)
            energies = np.nanmedian(d["DiffElectronEffectiveEnergy"][:], axis=0)
        cols = {"e_gt2MeV": np.nanmedian(e_int, axis=1)}
        diff = np.nanmedian(e_diff, axis=1)
        for i in range(diff.shape[1]):
            cols[f"e_diff_E{i + 1}_{energies[i]:.0f}keV"] = diff[:, i]
        df = pd.DataFrame(cols, index=pd.DatetimeIndex(t, name="time"))
        hourly = df.resample("1h").median()
        hourly.to_csv(out)
    except Exception as e:
        return f"read-error {day}: {e}"
    finally:
        path.unlink(missing_ok=True)
    return "ok"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("start")
    p.add_argument("end")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    DAILY.mkdir(parents=True, exist_ok=True)
    start, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
    days = [start + timedelta(n) for n in range((end - start).days + 1)]
    problems = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, res in enumerate(ex.map(process_day, days, chunksize=10), 1):
            if res not in ("ok", "skip"):
                problems.append(res)
            if i % 100 == 0:
                print(f"{i}/{len(days)} days done, {len(problems)} problems", flush=True)
    print(f"Finished. {len(problems)} problem days.")
    for pr in problems:
        print(" ", pr)


if __name__ == "__main__":
    sys.exit(main())

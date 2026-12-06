"""Build the small data files the dashboard reads, from the repo's data/csv exports.

Run from the dashboard folder:  python scripts/build_data.py

Outputs (in dashboard/data/):
  path_features.csv  release-path features for every film with a U.S. theatrical date on
                     or before 2026-10-01 (same recipe as data_processingRowan.ipynb, Q5)
  box_office.csv     worldwide / domestic gross and budget for films in full_data.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT.parent / "data" / "csv"
OUT = ROOT / "data"
SNAPSHOT = pd.Timestamp("2026-10-01")


def build_path_features():
    fs = pd.read_csv(CSV / "film_summary.csv", usecols=[
        "tmdb_id", "title", "first_festival_date", "first_theatrical", "first_theatrical_cc",
        "us_theatrical", "us_digital", "earliest_any"])
    for col in ["first_festival_date", "first_theatrical", "us_theatrical", "us_digital", "earliest_any"]:
        fs[col] = pd.to_datetime(fs[col])
    path = fs.dropna(subset=["us_theatrical"])
    path = path[path["us_theatrical"] <= SNAPSHOT].copy()

    win = pd.read_csv(CSV / "windows.csv", usecols=["tmdb_id", "country", "days_theatrical_to_digital"],
                      low_memory=False)
    path = path.merge(win.groupby("tmdb_id")["country"].nunique().rename("n_countries_released"),
                      how="left", on="tmdb_id")
    path["n_countries_released"] = path["n_countries_released"].fillna(1)
    path["days_first_to_us"] = (path["us_theatrical"] - path["earliest_any"]).dt.days.clip(lower=0)
    path["home_before_us"] = ((path["first_theatrical_cc"] != "US")
                              & (path["first_theatrical"] < path["us_theatrical"])).astype(int)
    path["festival_first"] = (path["first_festival_date"].notna()
                              & (path["first_festival_date"] < path["first_theatrical"])).astype(int)
    path["digital_first_us"] = (path["us_digital"].notna()
                                & (path["us_digital"] < path["us_theatrical"])).astype(int)
    path["us_release_year"] = path["us_theatrical"].dt.year
    us = win[win["country"] == "US"][["tmdb_id", "days_theatrical_to_digital"]].rename(
        columns={"days_theatrical_to_digital": "days_thea_to_dig_us"})
    path = path.merge(us, how="left", on="tmdb_id")
    path["has_us_digital_date"] = path["days_thea_to_dig_us"].notna().astype(int)

    bo = pd.read_csv(CSV / "box_office_summary.csv", usecols=["tmdb_id", "domestic_usd"])
    path = path.merge(bo.dropna().drop_duplicates("tmdb_id"), how="left", on="tmdb_id")

    path["log_days_first_to_us"] = np.log1p(path["days_first_to_us"])
    path["log_n_countries"] = np.log1p(path["n_countries_released"])
    keep = ["tmdb_id", "title", "us_release_year", "n_countries_released", "days_first_to_us",
            "days_thea_to_dig_us", "domestic_usd", "log_n_countries", "log_days_first_to_us",
            "home_before_us", "festival_first", "digital_first_us", "has_us_digital_date"]
    path = path[keep].dropna(subset=["log_n_countries", "log_days_first_to_us"])
    path.to_csv(OUT / "path_features.csv", index=False)
    return path


def build_box_office():
    ids = pd.read_csv(OUT / "full_data.csv", usecols=["tmdb_id"])["tmdb_id"]
    bo = pd.read_csv(CSV / "box_office_summary.csv",
                     usecols=["tmdb_id", "worldwide_usd", "domestic_usd", "budget_usd", "distributor"])
    bo = bo[bo["tmdb_id"].isin(ids)].drop_duplicates("tmdb_id")
    bo.to_csv(OUT / "box_office.csv", index=False)
    return bo


if __name__ == "__main__":
    p = build_path_features()
    print(f"path_features.csv: {len(p):,} films")
    b = build_box_office()
    print(f"box_office.csv: {len(b):,} films ({b['worldwide_usd'].notna().sum():,} with worldwide gross)")

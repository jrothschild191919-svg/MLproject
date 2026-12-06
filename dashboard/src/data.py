"""Loading the CSVs and creating the few columns the dashboard needs (no Streamlit)."""
import numpy as np
import pandas as pd

from .config import (
    BOX_OFFICE_PATH, DATA_PATH, NEGATIVE, PATH_DATA, POSITIVE, TARGET, TARGET_BINARY,
)
from .names import country_name, language_name

REQUIRED_COLUMNS = [
    "us_theatrical", "us_theatrical_within_2yrs", "first_festival_date", "origin_country",
    "origin_first", "fest40", "primary_genre", "original_language", "premiere_year", "runtime_tmdb",
    "n_festivals", "n_genres", "is_english", "n_directors", "n_writers", "n_producers",
]


def _count_countries(value):
    if pd.isna(value):
        return np.nan
    parts = [p for p in str(value).split("|") if p.strip()]
    return float(len(parts)) if parts else np.nan


TOP_FESTIVALS = 19  # slide 5: the 19 most common first festivals, everything else is "Other"


def festival_groups(first_festival_top40):
    """First festival if it is one of the 19 most common, else 'Other' (as in eda.ipynb / slide 5)."""
    counts = first_festival_top40[first_festival_top40 != "Other"].value_counts()
    top = set(counts.head(TOP_FESTIVALS).index)
    return first_festival_top40.where(first_festival_top40.isin(top), "Other")


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Read full_data.csv and add display columns. Model inputs are left exactly as in the
    notebooks (no values are altered)."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"The CSV is missing required columns: {missing}")

    df[TARGET_BINARY] = df[TARGET_BINARY].astype(int)
    df[TARGET] = np.where(df[TARGET_BINARY] == 1, POSITIVE, NEGATIVE)
    df["n_countries"] = df["origin_country"].apply(_count_countries)
    df["origin_country_first"] = df["origin_first"]
    df["festival_group"] = festival_groups(df["fest40"])
    df["origin_name"] = df["origin_first"].map(country_name)
    df["language_name"] = df["original_language"].map(language_name)
    df["origin_countries_names"] = df["origin_country"].fillna("").map(
        lambda s: ", ".join(country_name(c) for c in s.split("|") if c))

    if BOX_OFFICE_PATH.exists():
        bo = pd.read_csv(BOX_OFFICE_PATH)
        df = df.merge(bo.rename(columns={"worldwide_usd": "worldwide_gross", "domestic_usd": "domestic_gross",
                                         "budget_usd": "budget", "distributor": "bom_distributor"}),
                      how="left", on="tmdb_id")
    return df


def load_path_data(path=PATH_DATA) -> pd.DataFrame:
    return pd.read_csv(path)

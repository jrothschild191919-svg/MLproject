"""Loading the CSV and creating the few columns the dashboard needs.

This module does not import Streamlit, so it is easy to test on its own.
"""
import numpy as np
import pandas as pd

from .config import (
    DATA_PATH, FESTIVAL_GROUPS, GROUP_OTHER, GROUP_OTHER_TOP40,
    NEGATIVE, NUMERIC_FEATURES, POSITIVE, TARGET, TARGET_BINARY,
)

REQUIRED_COLUMNS = [
    "us_theatrical", "origin_country", "origin_first", "fest40", "primary_genre",
    "original_language", "premiere_year", "runtime_tmdb", "n_festivals", "n_genres",
    "is_english", "n_directors", "n_writers", "n_producers",
]


def _count_countries(value):
    """'US|GB' -> 2.  Missing -> NaN (the model imputes it later)."""
    if pd.isna(value):
        return np.nan
    parts = [p for p in str(value).split("|") if p.strip()]
    return float(len(parts)) if parts else np.nan


def _festival_group(first_festival):
    for group, festivals in FESTIVAL_GROUPS.items():
        if first_festival in festivals:
            return group
    return GROUP_OTHER if first_festival == "Other" or pd.isna(first_festival) else GROUP_OTHER_TOP40


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Read the CSV and add: release_label, release_binary, n_countries,
    origin_country_first and festival_group."""
    df = pd.read_csv(path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"The CSV is missing required columns: {missing}")

    # Target: a film is "Released" if it has a U.S. theatrical date.
    df[TARGET] = np.where(df["us_theatrical"].notna(), POSITIVE, NEGATIVE)
    df[TARGET_BINARY] = (df[TARGET] == POSITIVE).astype(int)

    # Derived predictors (not in the raw file)
    df["n_countries"] = df["origin_country"].apply(_count_countries)
    df["origin_country_first"] = df["origin_first"]
    df["festival_group"] = df["fest40"].apply(_festival_group)

    # Make sure numeric columns really are numeric; impossible runtimes become missing.
    for col in NUMERIC_FEATURES + ["premiere_year"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.loc[df["runtime_tmdb"] <= 0, "runtime_tmdb"] = np.nan

    return df

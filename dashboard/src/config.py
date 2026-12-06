"""Central settings: file paths, column lists, colors and display labels.

Everything that depends on the dataset's column names lives here, so if
your data changes you usually only need to edit this one file.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "full_data.csv"
RANDOM_STATE = 42

# ----------------------------------------------------------------------------
# Target
# ----------------------------------------------------------------------------
TARGET = "release_label"        # text label used in charts
TARGET_BINARY = "us_theatrical_within_2yrs"  # 1 = U.S. theatrical release within 2 years of the first festival
POSITIVE = "Released"
NEGATIVE = "Not Released"
TARGET_TEXT = "U.S. theatrical release within 2 years of the film's first festival"
MODEL_DIR = ROOT / "data" / "models"
PATH_DATA = ROOT / "data" / "path_features.csv"
BOX_OFFICE_PATH = ROOT / "data" / "box_office.csv"

# ----------------------------------------------------------------------------
# Model predictors (shared by Logistic Regression and KNN)
# ----------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "runtime_tmdb", "n_festivals", "n_countries", "n_genres",
    "is_english", "n_directors", "n_writers", "n_producers",
]
CATEGORICAL_FEATURES = [
    "primary_genre", "festival_group", "original_language", "origin_country_first",
]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns that must NEVER be used as predictors (they reveal or follow the outcome).
EXCLUDED_FROM_MODELS = {
    "us_theatrical": "defines the target (U.S. theatrical date)",
    "us_theatrical_within_2yrs": "derived from the target",
    "first_theatrical": "release date: outcome information",
    "first_theatrical_cc": "release country: outcome information",
    "us_digital": "U.S. digital release date: outcome information",
    "earliest_any": "earliest release of any kind: outcome information",
    "vote_count": "audience votes only accumulate after a film is distributed",
    "tmdb_id": "identifier",
    "title": "identifier",
}

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
COLORS = {POSITIVE: "#1B998B", NEGATIVE: "#E4572E"}
MODEL_COLORS = {"Logistic Regression": "#1B998B", "KNN": "#3A6EA5"}
PLOTLY_TEMPLATE = "plotly_white"

FEATURE_LABELS = {
    "runtime_tmdb": "Runtime (min)",
    "n_festivals": "Number of festivals",
    "n_countries": "Number of origin countries",
    "n_genres": "Number of genres",
    "is_english": "English-language (0/1)",
    "n_directors": "Number of directors",
    "n_writers": "Number of writers",
    "n_producers": "Number of producers",
    "premiere_year": "Premiere year",
    "is_us_production": "U.S. production (0/1)",
    "is_documentary": "Documentary (0/1)",
    "worldwide_gross": "Worldwide gross (USD)",
}

# ----------------------------------------------------------------------------
# K-Means: release-path archetypes (kmeans_archetypes.ipynb). Films with a U.S.
# theatrical date on or before 2026-10-01, described by HOW they reached the market.
# ----------------------------------------------------------------------------
CLUSTER_CANDIDATES = ["log_n_countries", "log_days_first_to_us", "home_before_us", "festival_first",
                      "digital_first_us", "has_us_digital_date"]
CLUSTER_DEFAULTS = list(CLUSTER_CANDIDATES)
CLUSTER_K_DEFAULT = 5
CLUSTER_SEED = 0
PATH_LABELS = {
    "log_n_countries": "Countries released in (log)",
    "log_days_first_to_us": "Days from first release to U.S. (log)",
    "home_before_us": "Home market before U.S. (0/1)",
    "festival_first": "Festival premiere first (0/1)",
    "digital_first_us": "U.S. digital before theaters (0/1)",
    "has_us_digital_date": "Has a U.S. digital date (0/1)",
}
# (phrase when HIGH, phrase when LOW)
CLUSTER_PHRASES = {
    "log_n_countries": ("released in many countries", "released in few countries"),
    "log_days_first_to_us": ("reached the U.S. long after their first release",
                             "reached the U.S. at or near their first release"),
    "home_before_us": ("opened in their home market before the U.S.", "opened in the U.S. first"),
    "festival_first": ("premiered at a festival", "had no festival premiere"),
    "digital_first_us": ("came out on U.S. digital before theaters", "played U.S. theaters before digital"),
    "has_us_digital_date": ("have a recorded U.S. digital release", "have no recorded U.S. digital release"),
}

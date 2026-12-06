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
TARGET_BINARY = "release_binary"  # 1 = Released, 0 = Not Released (used by models)
POSITIVE = "Released"
NEGATIVE = "Not Released"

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
# Derived column: festival_group (the CSV has no such column)
# It buckets each film's *first* festival (column `fest40`) into 4 groups.
# Edit the lists below to change the grouping.
# ----------------------------------------------------------------------------
FESTIVAL_GROUPS = {
    "Cannes / Venice / Berlin": [
        "Cannes Film Festival", "Venice Film Festival",
        "Berlin International Film Festival", "Directors' Fortnight",
    ],
    "North American showcase": [
        "Sundance Film Festival", "Toronto International Film Festival",
        "Telluride Film Festival", "New York Film Festival",
        "South by Southwest Film Festival", "Tribeca Festival",
        "Austin Film Festival", "Montreal World Film Festival",
    ],
}
GROUP_OTHER_TOP40 = "Other top-40 festival"
GROUP_OTHER = "Other / smaller festival"

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
COLORS = {POSITIVE: "#1B998B", NEGATIVE: "#E4572E"}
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
}

# ----------------------------------------------------------------------------
# K-Means: features allowed for clustering. Outcome variables (release label,
# box office, reviews/votes, awards, release dates) are deliberately absent.
# ----------------------------------------------------------------------------
CLUSTER_CANDIDATES = [
    "n_festivals", "n_countries", "runtime_tmdb", "n_genres",
    "n_directors", "n_writers", "n_producers",
    "premiere_year", "is_english", "is_us_production", "is_documentary",
]
CLUSTER_DEFAULTS = ["n_festivals", "n_countries", "runtime_tmdb", "n_producers"]

# (phrase when HIGH, phrase when LOW) used to name clusters automatically
CLUSTER_PHRASES = {
    "n_festivals": ("Heavy festival circuit", "Light festival circuit"),
    "n_countries": ("Multi-country co-productions", "Single-country productions"),
    "runtime_tmdb": ("Long runtime", "Short runtime"),
    "n_genres": ("Genre-blending", "Single-genre"),
    "n_directors": ("Multi-director", "Few directors"),
    "n_writers": ("Large writing teams", "Small writing teams"),
    "n_producers": ("Large producer teams", "Lean producer teams"),
    "premiere_year": ("Recent premieres", "Older premieres"),
    "is_english": ("English-language", "Non-English"),
    "is_us_production": ("U.S. productions", "Non-U.S. productions"),
    "is_documentary": ("Documentaries", "Non-documentaries"),
}

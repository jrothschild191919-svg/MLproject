"""Model definitions shared by the dashboard and scripts/build_models.py.

Everything here mirrors the project notebooks (and therefore the slide deck):

Logistic regression (logistic_regression.ipynb)
  * target  us_theatrical_within_2yrs
  * sample  first festival in 2000-2024, US date not before the first festival (26,854 films)
  * split   by first-festival year: train <= 2018, validation 2019-2020, test >= 2021
  * features  film-only (48) or film + festival (88); n_festivals is EXCLUDED (lifetime
              festival exposure is not known at prediction time)
  * models  standard (C = 1e6), ridge (L2, lbfgs) and lasso (L1, saga), no class weights
  * threshold  the F1-maximising threshold on the validation set
  * selection  best validation PR-AUC -> film + festival, lasso, C = 1.0, threshold 0.39
  * test     refit on train + validation, scored once on the test years

KNN (knn_model.ipynb)
  * target  us_theatrical_within_2yrs
  * split   by premiere year: train 2000-2018, test 2019-2024
  * features  88: the 9 film characteristics (incl. n_festivals) + genre, festival and
              origin dummies, all standardized
  * tuning  5-fold stratified CV on the training years, scored by balanced accuracy,
            K in {1, 5, 15, 31, 61, 121} x {euclidean, manhattan} x {uniform, distance}
  * selection  K = 5, euclidean, uniform (threshold 0.5, i.e. majority vote)
"""
import re

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score, log_loss,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import TARGET_BINARY

LR_SEED = 6021
CV_SEED = 42

# ----------------------------------------------------------------------------
# Feature lists (column names come from full_data.csv)
# ----------------------------------------------------------------------------
LR_NUMERIC = ["runtime_tmdb", "premiere_year", "n_genres", "n_directors", "n_writers", "n_producers"]
FILM_BINARY = ["is_documentary", "is_us_production", "is_english"]
KNN_BASE = ["runtime_tmdb", "n_festivals", "n_genres", "n_directors", "n_writers", "n_producers",
            "is_us_production", "is_english", "is_documentary"]


def genre_cols(df):
    return [c for c in df.columns if c.startswith("genre_")]


def festival_cols(df):
    return [c for c in df.columns if c.startswith("fest_") and c != "fest_lasso"]


def origin_cols(df):
    return [c for c in df.columns if c.startswith("origin_")
            and c not in ("origin_first", "origin20", "origin_country")
            and pd.api.types.is_numeric_dtype(df[c])]


def lr_features(df, feature_set="film_plus_festival"):
    film = LR_NUMERIC + FILM_BINARY + genre_cols(df) + origin_cols(df)
    return film + festival_cols(df) if feature_set == "film_plus_festival" else film


def knn_features(df):
    return KNN_BASE + genre_cols(df) + festival_cols(df) + origin_cols(df)


LEAKY = {"us_theatrical", "us_theatrical_within_2yrs", "first_theatrical", "first_theatrical_cc",
         "us_digital", "earliest_any", "first_festival_date", "vote_count"}

# ----------------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------------
LR_SPLIT_TEXT = {"train": "Train (first festival 2000–2018)", "val": "Validation (2019–2020)",
                 "test": "Test (2021–2024)"}
KNN_SPLIT_TEXT = {"train": "Train (premiere 2000–2018)", "test": "Test (premiere 2019–2024)"}


def lr_sample(df):
    """The logistic-regression analytic sample (26,854 films)."""
    ffd = pd.to_datetime(df["first_festival_date"], errors="coerce")
    ust = pd.to_datetime(df["us_theatrical"], errors="coerce")
    us_before_fest = ust.notna() & ffd.notna() & (ust < ffd)
    year = ffd.dt.year
    keep = ~us_before_fest & year.between(2000, 2024)
    return df.loc[keep], year[keep]


def lr_split_index(df):
    sample, year = lr_sample(df)
    return {"train": sample.index[year <= 2018],
            "val": sample.index[year.between(2019, 2020)],
            "test": sample.index[year >= 2021]}


def knn_split_index(df):
    return {"train": df.index[df["premiere_year"].between(2000, 2018)],
            "test": df.index[df["premiere_year"].between(2019, 2024)]}


# ----------------------------------------------------------------------------
# Pipelines
# ----------------------------------------------------------------------------
LR_MODELS = {  # name: (label, Cs from the notebook grid)
    "lasso_logit": ("Lasso (L1)", [0.01, 0.1, 1.0, 3.0, 10.0]),
    "ridge_logit": ("Ridge (L2)", [0.01, 0.1, 1.0, 3.0, 10.0, 30.0]),
    "standard_logit": ("Standard (unpenalized, C = 1e6)", [1e6]),
}
FEATURE_SET_LABELS = {"film_plus_festival": "Film + festival (88 features)",
                      "film_only": "Film only (48 features)"}
CHOSEN_LR = {"feature_set": "film_plus_festival", "model": "lasso_logit", "C": 1.0}
CHOSEN_KNN = {"k": 5, "metric": "euclidean", "weights": "uniform"}
KNN_K_GRID = [1, 5, 15, 31, 61, 121]


def _new_sklearn():
    major, minor = sklearn.__version__.split(".")[:2]
    return (int(major), int(re.sub(r"\D", "", minor) or 0)) >= (1, 8)


def make_logistic(model, C):
    if model == "lasso_logit":
        kw = dict(solver="saga", max_iter=4000)
        kw.update(dict(l1_ratio=1) if _new_sklearn() else dict(penalty="l1"))
    else:
        kw = dict(solver="lbfgs", max_iter=2000)
        kw.update(dict(l1_ratio=0) if _new_sklearn() else dict(penalty="l2"))
    return LogisticRegression(C=C, random_state=LR_SEED, **kw)


def lr_pipeline(features, model, C):
    num = [c for c in LR_NUMERIC if c in features]
    other = [c for c in features if c not in num]
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), num),
        ("bin", Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]), other),
    ], remainder="drop", sparse_threshold=0.0)
    return Pipeline([("pre", pre), ("clf", make_logistic(model, C))])


def knn_pipeline(k, metric, weights):
    return Pipeline([("scaler", StandardScaler()),
                     ("knn", KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights,
                                                  n_jobs=-1))])


def best_f1_threshold(y_true, proba):
    grid = np.linspace(0.05, 0.95, 181)
    f1s = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
METRIC_NAMES = ["Balanced accuracy", "Precision", "Recall", "F1", "ROC AUC", "PR AUC", "Log loss"]
LOWER_IS_BETTER = {"Log loss"}
THRESHOLD_FREE = {"ROC AUC", "PR AUC", "Log loss"}


def ranking_metrics(y_true, proba):
    """Metrics that depend only on the probabilities (NOT on the threshold)."""
    return {"ROC AUC": roc_auc_score(y_true, proba),
            "PR AUC": average_precision_score(y_true, proba),
            "Log loss": log_loss(y_true, np.clip(proba, 1e-15, 1 - 1e-15), labels=[0, 1])}


def threshold_metrics(y_true, proba, threshold):
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "Accuracy": float((pred == np.asarray(y_true)).mean()),
        "Balanced accuracy": balanced_accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]),
    }


def all_metrics(y_true, proba, threshold):
    return {**threshold_metrics(y_true, proba, threshold), **ranking_metrics(y_true, proba)}


def threshold_sweep(y_true, proba, thresholds):
    rows = []
    for t in thresholds:
        m = threshold_metrics(y_true, proba, t)
        rows.append({"Threshold": t, **{k: m[k] for k in ["Balanced accuracy", "Precision", "Recall", "F1"]}})
    return pd.DataFrame(rows)


def split_summary(df, index_by_split, labels):
    rows = []
    for name, idx in index_by_split.items():
        y = df.loc[idx, TARGET_BINARY]
        rows.append({"Split": labels[name], "Films": len(y), "Released within 2 yrs": int(y.sum()),
                     "Release rate": y.mean()})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Coefficient names
# ----------------------------------------------------------------------------
def pretty_feature(raw):
    name = raw.split("__", 1)[1] if "__" in raw else raw
    for prefix, label in [("genre_", "Genre: "), ("fest_", "Festival: "), ("origin_", "Origin: ")]:
        if name.startswith(prefix):
            return label + name[len(prefix):]
    return name

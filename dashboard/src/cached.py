"""Cached loaders and model fits.

Logistic regression results come from data/models/ (built by scripts/build_models.py,
which re-runs the notebook's full tuning grid; saga-lasso fits take about a minute each,
too slow to do live). KNN fits in about a second, so it is fitted live and cached.
Arguments starting with an underscore are not hashed by Streamlit.
"""
import warnings

import joblib
import pandas as pd
import streamlit as st

from .config import MODEL_DIR, TARGET_BINARY
from .data import load_data, load_path_data
from .modeling import knn_features, knn_pipeline, knn_split_index, lr_split_index

try:  # models were saved with scikit-learn 1.7.1; 1.7.x loads them identically
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except ImportError:
    pass


class MissingModels(RuntimeError):
    pass


@st.cache_data(show_spinner="Loading data…")
def get_data():
    return load_data()


@st.cache_data(show_spinner="Loading release-path data…")
def get_path_data():
    return load_path_data()


@st.cache_resource(show_spinner=False)
def get_lr_grid():
    path = MODEL_DIR / "lr_grid.joblib"
    if not path.exists():
        raise MissingModels("Run `python scripts/build_models.py` once to create data/models/.")
    return joblib.load(path)


@st.cache_resource(show_spinner=False)
def get_lr_chosen_pipe():
    return joblib.load(MODEL_DIR / "lr_chosen.joblib")


@st.cache_data(show_spinner=False)
def get_knn_cv():
    return pd.read_csv(MODEL_DIR / "knn_cv.csv")


@st.cache_data(show_spinner=False)
def get_lr_index(_df):
    return lr_split_index(_df)


@st.cache_data(show_spinner=False)
def get_knn_index(_df):
    return knn_split_index(_df)


@st.cache_resource(show_spinner="Fitting KNN on 2000–2018 films…", max_entries=16)
def knn_pipe(_df, k, metric, weights):
    idx = knn_split_index(_df)
    feats = knn_features(_df)
    return knn_pipeline(k, metric, weights).fit(_df.loc[idx["train"], feats], _df.loc[idx["train"], TARGET_BINARY])


@st.cache_data(show_spinner="Scoring KNN on the 2019–2024 test films…", max_entries=16)
def knn_test_proba(_df, k, metric, weights):
    idx = knn_split_index(_df)
    return knn_pipe(_df, k, metric, weights).predict_proba(_df.loc[idx["test"], knn_features(_df)])[:, 1]

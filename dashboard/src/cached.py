"""Cached wrappers so models train once per setting, not on every click.

Arguments starting with an underscore are NOT hashed by Streamlit (they are
large and never change), which keeps the app fast.
"""
import streamlit as st

from .data import load_data
from .modeling import (
    KNN_K_GRID, fit_knn, fit_logistic, knn_probabilities_by_k,
    logistic_coefficients, split_data,
)


@st.cache_data(show_spinner="Loading data…")
def get_data():
    return load_data()


@st.cache_data(show_spinner=False)
def get_splits(_df):
    return split_data(_df)


@st.cache_data(show_spinner="Training logistic regression…")
def train_logistic(_splits, penalty_choice, C):
    pipe = fit_logistic(_splits, penalty_choice, C)
    return pipe.predict_proba(_splits["X_val"])[:, 1], logistic_coefficients(pipe)


@st.cache_data(show_spinner="Training KNN…")
def train_knn(_splits, k, metric, weights):
    pipe = fit_knn(_splits, k, metric, weights)
    return pipe.predict_proba(_splits["X_val"])[:, 1]


@st.cache_data(show_spinner="Comparing K values (Manhattan can take ~10 s the first time)…")
def knn_sweep(_splits, metric, weights):
    return knn_probabilities_by_k(_splits, KNN_K_GRID, metric, weights)

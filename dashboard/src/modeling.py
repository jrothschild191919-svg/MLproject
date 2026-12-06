"""Shared machine-learning helpers for Logistic Regression and KNN.

No Streamlit code here. Key rules followed throughout:
  * one stratified 60/20/20 split, used by both models;
  * preprocessing lives INSIDE the scikit-learn Pipeline, so imputers, scalers
    and encoders are fitted on the training rows only;
  * models are scored on the validation set (the test set stays untouched).
"""
import re

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score, confusion_matrix, f1_score, log_loss,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    CATEGORICAL_FEATURES, EXCLUDED_FROM_MODELS, MODEL_FEATURES, NUMERIC_FEATURES,
    RANDOM_STATE, TARGET_BINARY,
)

# Categories seen fewer than this many times in training are pooled into one
# "rare" bucket (keeps the one-hot matrix small; avoids learning from noise).
MIN_CATEGORY_COUNT = 30


# ----------------------------------------------------------------------------
# Data split
# ----------------------------------------------------------------------------
def split_data(df: pd.DataFrame) -> dict:
    """Stratified 60% train / 20% validation / 20% test split."""
    leaked = set(MODEL_FEATURES) & set(EXCLUDED_FROM_MODELS)
    assert not leaked, f"Leaky columns used as predictors: {leaked}"

    X, y = df[MODEL_FEATURES], df[TARGET_BINARY]
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=RANDOM_STATE)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=RANDOM_STATE)
    return dict(X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
                X_test=X_test, y_test=y_test)


def split_summary(splits: dict) -> pd.DataFrame:
    rows = []
    for name in ["train", "val", "test"]:
        y = splits[f"y_{name}"]
        rows.append({"Split": {"train": "Training (60%)", "val": "Validation (20%)",
                               "test": "Test (20%, held out)"}[name],
                     "Films": len(y), "Released": int(y.sum()),
                     "Release rate": y.mean()})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Preprocessing + pipelines
# ----------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """Median-impute + scale numbers; most-frequent-impute + one-hot categories."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=MIN_CATEGORY_COUNT,
                                 sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])


def _sklearn_version():
    major, minor = sklearn.__version__.split(".")[:2]
    return int(major), int(re.sub(r"\D", "", minor) or 0)


PENALTY_CHOICES = ["None (unpenalized)", "L2 (Ridge)", "L1 (Lasso)"]


def make_logistic(penalty_choice: str, C: float) -> LogisticRegression:
    """LogisticRegression with balanced class weights.

    scikit-learn 1.8 replaced the `penalty=` argument with `l1_ratio=`/`C=`,
    so we pick the right spelling for the installed version.
    """
    common = dict(class_weight="balanced", max_iter=3000, random_state=RANDOM_STATE)
    new_api = _sklearn_version() >= (1, 8)
    if penalty_choice.startswith("None"):
        return LogisticRegression(C=np.inf, **common) if new_api else \
            LogisticRegression(penalty=None, **common)
    if penalty_choice.startswith("L2"):
        return LogisticRegression(C=C, l1_ratio=0, **common) if new_api else \
            LogisticRegression(penalty="l2", C=C, **common)
    return LogisticRegression(C=C, l1_ratio=1, solver="liblinear", **common) if new_api else \
        LogisticRegression(penalty="l1", C=C, solver="liblinear", **common)


def fit_logistic(splits: dict, penalty_choice: str, C: float) -> Pipeline:
    pipe = Pipeline([("preprocess", build_preprocessor()),
                     ("model", make_logistic(penalty_choice, C))])
    return pipe.fit(splits["X_train"], splits["y_train"])


def fit_knn(splits: dict, k: int, metric: str, weights: str) -> Pipeline:
    pipe = Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", KNeighborsClassifier(n_neighbors=k, metric=metric,
                                       weights=weights, n_jobs=-1)),
    ])
    return pipe.fit(splits["X_train"], splits["y_train"])


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
METRIC_NAMES = ["Balanced accuracy", "Precision", "Recall", "F1", "ROC AUC", "Log loss"]
LOWER_IS_BETTER = {"Log loss"}


def ranking_metrics(y_true, proba) -> dict:
    """Metrics that depend only on the probabilities (NOT on the threshold)."""
    return {"ROC AUC": roc_auc_score(y_true, proba),
            "Log loss": log_loss(y_true, np.clip(proba, 1e-15, 1 - 1e-15), labels=[0, 1])}


def threshold_metrics(y_true, proba, threshold: float) -> dict:
    """Metrics that change when the decision threshold moves."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "Balanced accuracy": balanced_accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]),
    }


def all_metrics(y_true, proba, threshold: float) -> dict:
    return {**threshold_metrics(y_true, proba, threshold), **ranking_metrics(y_true, proba)}


def threshold_sweep(y_true, proba, thresholds) -> pd.DataFrame:
    """Re-score the SAME probabilities at many thresholds (no retraining)."""
    rows = []
    for t in thresholds:
        m = threshold_metrics(y_true, proba, t)
        rows.append({"Threshold": t, **{k: m[k] for k in
                     ["Balanced accuracy", "Precision", "Recall", "F1"]}})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Logistic regression coefficients
# ----------------------------------------------------------------------------
def _pretty_feature_name(raw: str) -> str:
    name = raw.split("__", 1)[1] if "__" in raw else raw
    for col in CATEGORICAL_FEATURES:
        if name.startswith(col + "_"):
            level = name[len(col) + 1:]
            level = "(rare categories pooled)" if level == "infrequent_sklearn" else level
            return f"{col} = {level}"
    return name


def logistic_coefficients(pipe: Pipeline) -> pd.DataFrame:
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    coefs = pipe.named_steps["model"].coef_.ravel()
    out = pd.DataFrame({"feature": [_pretty_feature_name(n) for n in names],
                        "coefficient": coefs})
    out["odds_ratio"] = np.exp(out["coefficient"])
    out["abs_coef"] = out["coefficient"].abs()
    return out.sort_values("abs_coef", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------
# KNN: probabilities for many K values from ONE neighbour search
# ----------------------------------------------------------------------------
KNN_K_GRID = [1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 51, 75, 101]


def knn_probabilities_by_k(splits: dict, ks, metric: str, weights: str) -> dict:
    """Return {K: P(Released) for each validation film}.

    The preprocessor is fitted on training data only. We search for the
    largest K's neighbours once, then read off the first K for each smaller K
    (identical to what scikit-learn would produce, but much faster).
    """
    prep = build_preprocessor().fit(splits["X_train"])
    X_tr, X_va = prep.transform(splits["X_train"]), prep.transform(splits["X_val"])
    y_tr = splits["y_train"].to_numpy()

    k_max = max(ks)
    nn = KNeighborsClassifier(n_neighbors=k_max, metric=metric, n_jobs=-1).fit(X_tr, y_tr)
    dist, idx = nn.kneighbors(X_va, n_neighbors=k_max)
    labels = y_tr[idx]

    result = {}
    for k in ks:
        lab, d = labels[:, :k], dist[:, :k]
        if weights == "uniform":
            result[k] = lab.mean(axis=1)
        else:  # distance-weighted; exact matches (distance 0) dominate, as in sklearn
            zero = d == 0
            with np.errstate(divide="ignore"):
                w = 1.0 / d
            rows = zero.any(axis=1)
            w[rows] = zero[rows].astype(float)
            result[k] = (w * lab).sum(axis=1) / w.sum(axis=1)
    return result

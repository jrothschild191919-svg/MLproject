"""Pre-compute the model grids from the project notebooks so the dashboard is instant.

Run from the dashboard folder:  python scripts/build_models.py      (about 5-15 minutes)

Writes dashboard/data/models/:
  lr_grid.joblib       every logistic configuration from logistic_regression.ipynb:
                       validation probabilities (fit on train), F1-best validation threshold,
                       convergence flag, coefficients, and test probabilities (refit on
                       train + validation, exactly as the notebook does)
  lr_chosen.joblib     the selected pipeline (film + festival, lasso, C = 1), fit on train + val
  knn_cv.csv           5-fold CV balanced accuracy for the knn_model.ipynb grid
"""
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import MODEL_DIR, TARGET_BINARY  # noqa: E402
from src.data import load_data  # noqa: E402
from src.modeling import (  # noqa: E402
    CHOSEN_LR, CV_SEED, KNN_K_GRID, LR_MODELS, best_f1_threshold, knn_features, knn_pipeline,
    knn_split_index, lr_features, lr_pipeline, lr_split_index, pretty_feature,
)


def fit_one(df, idx, feature_set, model, C):
    feats = lr_features(df, feature_set)
    tr, va, te = idx["train"], idx["val"], idx["test"]
    y = df[TARGET_BINARY]
    pipe = lr_pipeline(feats, model, C)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipe.fit(df.loc[tr, feats], y[tr])
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    p_val = pipe.predict_proba(df.loc[va, feats])[:, 1]
    coefs = pd.DataFrame({"feature": [pretty_feature(n) for n in pipe[:-1].get_feature_names_out()],
                          "raw": pipe[:-1].get_feature_names_out(),
                          "coefficient": pipe[-1].coef_.ravel()})
    final = lr_pipeline(feats, model, C)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        final.fit(df.loc[tr.append(va), feats], y[tr.append(va)])
    p_test = final.predict_proba(df.loc[te, feats])[:, 1]
    key = (feature_set, model, float(C))
    print("done", key, flush=True)
    return key, dict(val_proba=p_val, threshold=best_f1_threshold(y[va], p_val), converged=converged,
                     coefs=coefs, intercept=float(pipe[-1].intercept_[0]), test_proba=p_test,
                     final_pipe=final if key == (CHOSEN_LR["feature_set"], CHOSEN_LR["model"],
                                                 CHOSEN_LR["C"]) else None)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    idx = lr_split_index(df)

    jobs = [(fs, m, C) for fs in ["film_plus_festival", "film_only"] for m, (_, Cs) in LR_MODELS.items()
            for C in Cs]
    results = Parallel(n_jobs=-1)(delayed(fit_one)(df, idx, *j) for j in jobs)
    grid = {}
    for key, res in results:
        pipe = res.pop("final_pipe")
        if pipe is not None:
            joblib.dump(pipe, MODEL_DIR / "lr_chosen.joblib")
        grid[key] = res
    joblib.dump({"grid": grid, "val_index": idx["val"], "test_index": idx["test"]}, MODEL_DIR / "lr_grid.joblib")
    print("LR grid saved:", len(grid), "configs")

    kidx = knn_split_index(df)
    feats = knn_features(df)
    search = GridSearchCV(knn_pipeline(5, "euclidean", "uniform"),
                          {"knn__n_neighbors": KNN_K_GRID, "knn__metric": ["euclidean", "manhattan"],
                           "knn__weights": ["uniform", "distance"]},
                          cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=CV_SEED),
                          scoring="balanced_accuracy", return_train_score=True, n_jobs=-1)
    search.fit(df.loc[kidx["train"], feats], df.loc[kidx["train"], TARGET_BINARY])
    cv = pd.DataFrame(search.cv_results_)
    out = pd.DataFrame({"k": cv["param_knn__n_neighbors"].astype(int), "metric": cv["param_knn__metric"],
                        "weights": cv["param_knn__weights"],
                        "cv_balanced_accuracy": cv["mean_test_score"], "cv_std": cv["std_test_score"],
                        "train_balanced_accuracy": cv["mean_train_score"]})
    out.to_csv(MODEL_DIR / "knn_cv.csv", index=False)
    print("KNN CV saved; best:", search.best_params_, round(search.best_score_, 4))


if __name__ == "__main__":
    main()

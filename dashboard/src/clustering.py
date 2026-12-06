"""K-Means helpers (no Streamlit). Clusters are DESCRIPTIVE, not predictive.

Mirrors kmeans_archetypes.ipynb: standardize the path features, KMeans(n_init=10,
random_state=0), silhouette on a 10,000-film sample (random_state=0).
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import CLUSTER_PHRASES, CLUSTER_SEED, PATH_LABELS

SILHOUETTE_SAMPLE = 10_000


def prepare_matrix(df, features, standardize=True, winsorize=False):
    X = df[features].copy()
    X = X.fillna(X.median())
    if winsorize:
        X = X.clip(lower=X.quantile(0.01), upper=X.quantile(0.99), axis=1)
    matrix = StandardScaler().fit_transform(X) if standardize else X.to_numpy(dtype=float)
    return X, matrix


def fit_kmeans(matrix, k):
    return KMeans(n_clusters=k, n_init=10, random_state=CLUSTER_SEED).fit(matrix)


def _sample_index(n):
    rng = np.random.default_rng(CLUSTER_SEED)
    return np.sort(rng.choice(n, size=min(SILHOUETTE_SAMPLE, n), replace=False))


def elbow_table(matrix, k_values=range(2, 11)):
    rows = []
    for k in k_values:
        km = fit_kmeans(matrix, k)
        rows.append({"K": k, "Inertia": km.inertia_,
                     "Silhouette": silhouette_score(matrix, km.labels_, sample_size=SILHOUETTE_SAMPLE,
                                                    random_state=CLUSTER_SEED)})
    return pd.DataFrame(rows)


def overall_silhouette(matrix, labels):
    return float(silhouette_score(matrix, labels, sample_size=SILHOUETTE_SAMPLE, random_state=CLUSTER_SEED))


def silhouette_by_cluster(matrix, labels):
    sample = _sample_index(len(matrix))
    vals = silhouette_samples(matrix[sample], labels[sample])
    return pd.Series(vals).groupby(labels[sample]).mean()


def pca_2d(matrix, feature_names):
    """2-D projection, variance share, and the loadings table (features x PC1/PC2)."""
    pca = PCA(n_components=2, random_state=CLUSTER_SEED)
    coords = pca.fit_transform(matrix)
    loadings = pd.DataFrame(pca.components_.T, index=feature_names, columns=["PC1", "PC2"])
    return coords, pca.explained_variance_ratio_, loadings


def describe_loadings(loadings, min_abs=0.3):
    """Plain-English reading of what high and low values of each component mean."""
    out = {}
    for pc in loadings.columns:
        col = loadings[pc]
        strong = col[col.abs() >= min_abs].sort_values(key=abs, ascending=False)
        if strong.empty:
            strong = col.reindex(col.abs().sort_values(ascending=False).index).head(2)
        high = [CLUSTER_PHRASES[f][0 if v > 0 else 1] for f, v in strong.items()]
        low = [CLUSTER_PHRASES[f][1 if v > 0 else 0] for f, v in strong.items()]
        drivers = ", ".join(f"{PATH_LABELS.get(f, f)} ({v:+.2f})" for f, v in strong.items())
        out[pc] = {"high": _join(high), "low": _join(low), "drivers": drivers}
    return out


def _join(parts):
    text = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return text[:-1] if text.endswith(".") else text  # the caller adds the full stop


# Archetype names exactly as on the slides, in the slides' order.
NOTEBOOK_NAMES = ["US-only release", "Imported after home run", "Festival-launched",
                  "Global release + fast digital", "Digital before theaters"]


def _rule_name(row):
    """The five archetype names used in the notebook / slides, assigned from centroid values."""
    if row.get("digital_first_us", 0) > 0.5:
        return "Digital before theaters"
    if row.get("festival_first", 0) > 0.5:
        return "Festival-launched"
    if row.get("home_before_us", 0) > 0.5:
        return "Imported after home run"
    if row.get("has_us_digital_date", 0) > 0.5 and row.get("log_n_countries", 0) > np.log1p(4):
        return "Global release + fast digital"
    return "US-only release"


def describe_clusters(processed, labels, features, min_abs_z=0.35):
    """Name each cluster. With the notebook's six features the slide names are used
    (when they come out unique); otherwise names come from the most distinctive features."""
    overall_mean, overall_std = processed.mean(), processed.std().replace(0, 1)
    means = processed.groupby(labels).mean()
    z = (means - overall_mean) / overall_std

    rule_names = None
    if set(features) == set(PATH_LABELS):
        rule_names = {c: _rule_name(means.loc[c]) for c in means.index}
        if len(set(rule_names.values())) != len(rule_names):
            rule_names = None

    out = {}
    for c in means.index:
        strong = z.loc[c][z.loc[c].abs() >= min_abs_z].sort_values(key=abs, ascending=False)
        if rule_names:
            name = rule_names[c]
        elif strong.empty:
            name = "Typical release path"
        else:
            name = " + ".join(CLUSTER_PHRASES[f][0 if v > 0 else 1].capitalize() for f, v in strong.head(2).items())
        traits = [f"{PATH_LABELS.get(f, f)} is {abs(v):.2f} SD {'above' if v > 0 else 'below'} average "
                  f"({means.loc[c, f]:.2f} vs. {overall_mean[f]:.2f})" for f, v in strong.head(3).items()] \
            or ["No feature differs strongly from the average."]
        out[c] = {"name": f"Cluster {c + 1}: {name}", "traits": traits}
    return out, z

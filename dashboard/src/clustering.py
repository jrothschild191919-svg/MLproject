"""K-Means helpers (no Streamlit). Clusters are DESCRIPTIVE, not predictive."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import CLUSTER_PHRASES, FEATURE_LABELS, RANDOM_STATE

SILHOUETTE_SAMPLE = 5000  # silhouette is O(n^2); a sample keeps the app fast


def prepare_matrix(df, features, standardize=True, winsorize=True):
    """Return (processed DataFrame, matrix used by K-Means).

    Missing values -> column median. Optional clipping at the 1st/99th
    percentile stops a few extreme films (e.g. an 800-minute runtime) from
    dominating. Standardizing gives every feature equal weight.
    """
    X = df[features].copy()
    X = X.fillna(X.median())
    if winsorize:
        X = X.clip(lower=X.quantile(0.01), upper=X.quantile(0.99), axis=1)
    matrix = StandardScaler().fit_transform(X) if standardize else X.to_numpy(dtype=float)
    return X, matrix


def fit_kmeans(matrix, k):
    return KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(matrix)


def _sample_index(n):
    rng = np.random.default_rng(RANDOM_STATE)
    return np.sort(rng.choice(n, size=min(SILHOUETTE_SAMPLE, n), replace=False))


def elbow_table(matrix, k_values=range(2, 11)) -> pd.DataFrame:
    """Inertia (for the elbow chart) and silhouette score for each K."""
    sample = _sample_index(len(matrix))
    rows = []
    for k in k_values:
        km = fit_kmeans(matrix, k)
        rows.append({"K": k, "Inertia": km.inertia_,
                     "Silhouette": silhouette_score(matrix[sample], km.labels_[sample])})
    return pd.DataFrame(rows)


def overall_silhouette(matrix, labels) -> float:
    sample = _sample_index(len(matrix))
    return float(silhouette_score(matrix[sample], labels[sample]))


def silhouette_by_cluster(matrix, labels) -> pd.Series:
    sample = _sample_index(len(matrix))
    vals = silhouette_samples(matrix[sample], labels[sample])
    return pd.Series(vals).groupby(labels[sample]).mean()


def pca_2d(matrix):
    """Project to 2 dimensions for plotting. Returns (coordinates, variance share)."""
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    return pca.fit_transform(matrix), pca.explained_variance_ratio_


def describe_clusters(processed, labels, features, min_abs_z=0.35):
    """Name each cluster from the features that set it apart.

    z = (cluster average - overall average) / overall std. Returns
    {cluster: {"name": str, "traits": [sentences]}}.
    """
    overall_mean, overall_std = processed.mean(), processed.std().replace(0, 1)
    means = processed.groupby(labels).mean()
    z = (means - overall_mean) / overall_std

    out = {}
    for c in means.index:
        strong = z.loc[c][z.loc[c].abs() >= min_abs_z].sort_values(key=abs, ascending=False)
        if strong.empty:
            name = "Typical mid-range films"
        else:
            phrases = [CLUSTER_PHRASES[f][0 if v > 0 else 1] for f, v in strong.head(2).items()]
            name = " + ".join(phrases)
        traits = [
            f"{FEATURE_LABELS.get(f, f)} is {abs(v):.1f} SD {'above' if v > 0 else 'below'} the "
            f"dataset average ({means.loc[c, f]:.1f} vs {overall_mean[f]:.1f})"
            for f, v in strong.head(3).items()
        ] or ["No feature differs strongly from the dataset average."]
        out[c] = {"name": f"Cluster {c + 1}: {name}", "traits": traits}
    return out, z

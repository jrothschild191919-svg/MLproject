"""Tab 4: K-Means clustering of films into descriptive archetypes."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.clustering import (
    describe_clusters, elbow_table, fit_kmeans, overall_silhouette, pca_2d, prepare_matrix,
    silhouette_by_cluster,
)
from src.config import (
    CLUSTER_CANDIDATES, CLUSTER_DEFAULTS, COLORS, FEATURE_LABELS, POSITIVE, TARGET,
)
from src.plots import style
from src.ui import show_chart, show_table


@st.cache_data(show_spinner="Computing elbow and silhouette for K = 2–10…")
def _elbow(_df, features, standardize, winsorize):
    _, matrix = prepare_matrix(_df, list(features), standardize, winsorize)
    return elbow_table(matrix)


@st.cache_data(show_spinner="Clustering…")
def _cluster(_df, features, standardize, winsorize, k):
    processed, matrix = prepare_matrix(_df, list(features), standardize, winsorize)
    km = fit_kmeans(matrix, k)
    coords, var = pca_2d(matrix)
    sil = silhouette_by_cluster(matrix, km.labels_)
    return dict(labels=km.labels_, inertia=km.inertia_, processed=processed,
                silhouette=overall_silhouette(matrix, km.labels_),
                coords=coords, variance=var, silhouette_by_cluster=sil)


def _label(f):
    return FEATURE_LABELS.get(f, f)


def render(df):
    st.header("K-Means: film archetypes")
    st.info("Clusters are **descriptive groupings** of how films are made and circulated — they are "
            "*not* predictions. The release label, box office, votes/reviews, awards and release "
            "dates are **never** used to fit clusters.")

    c1, c2, c3 = st.columns([2.2, 1.2, 1.2])
    features = c1.multiselect("Clustering features (choose 2–6)", CLUSTER_CANDIDATES,
                              default=CLUSTER_DEFAULTS, format_func=_label, key="km_features")
    k = c2.slider("Number of clusters (K)", 2, 10, 4, key="km_k")
    scaling = c3.radio("Feature scaling", ["Standardized", "Raw"], key="km_scaling",
                       help="Standardized gives every feature equal weight. With raw values, "
                            "features with large numbers (runtime, year) dominate.")
    winsorize = st.checkbox("Limit extreme values to the 1st–99th percentile", value=True, key="km_wins",
                            help="Stops a handful of outliers (e.g. an 800-minute film) from "
                                 "dragging cluster centres.")

    if not 2 <= len(features) <= 6:
        st.warning("Please select between 2 and 6 features to continue.")
        return
    standardize = scaling == "Standardized"
    feats = tuple(features)
    if not standardize:
        st.caption("⚠️ Raw features: distances are dominated by the features with the largest numbers.")

    result = _cluster(df, feats, standardize, winsorize, k)
    labels, processed = result["labels"], result["processed"]
    descriptions, z = describe_clusters(processed, labels, list(feats))
    names = {c: d["name"] for c, d in descriptions.items()}
    cluster_names = pd.Series(labels).map(names)
    order = [names[c] for c in sorted(names)]
    overall_sil = result["silhouette"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Films clustered", f"{len(df):,}")
    m2.metric("Clusters (K)", k)
    m3.metric("Silhouette (sampled)", f"{overall_sil:.3f}",
              help="Between −1 and 1. Higher means tighter, better-separated clusters. "
                   "Roughly: >0.5 strong, 0.25–0.5 reasonable, <0.25 weak structure.")
    m4.metric("Inertia", f"{result['inertia']:,.0f}", help="Within-cluster sum of squares (lower = tighter).")

    # ---- 2D visualization ---------------------------------------------------
    st.subheader("Cluster map")
    view = st.radio("2-D view", ["PCA projection (all features)", "Pick two features"],
                    horizontal=True, key="km_view")
    plot_df = pd.DataFrame({"Cluster": cluster_names})
    if view.startswith("PCA"):
        plot_df["x"], plot_df["y"] = result["coords"][:, 0], result["coords"][:, 1]
        xlab = f"PC1 ({result['variance'][0]:.0%} of variance)"
        ylab = f"PC2 ({result['variance'][1]:.0%} of variance)"
    else:
        a, b = st.columns(2)
        fx = a.selectbox("X axis", list(feats), format_func=_label, key="km_x")
        fy = b.selectbox("Y axis", list(feats), index=min(1, len(feats) - 1),
                         format_func=_label, key="km_y")
        plot_df["x"], plot_df["y"] = processed[fx].to_numpy(), processed[fy].to_numpy()
        xlab, ylab = _label(fx), _label(fy)
    sample = plot_df.sample(min(5000, len(plot_df)), random_state=42)
    fig = px.scatter(sample, x="x", y="y", color="Cluster", opacity=0.55,
                     category_orders={"Cluster": order},
                     labels={"x": xlab, "y": ylab})
    fig.update_traces(marker=dict(size=6))
    show_chart(style(fig, "Films coloured by cluster (random sample of up to 5,000)", height=480))

    # ---- elbow + silhouette ---------------------------------------------------
    st.subheader("Choosing K")
    elbow = _elbow(df, feats, standardize, winsorize)
    e1, e2 = st.columns(2)
    for col, metric, title in [(e1, "Inertia", "Elbow chart: inertia vs. K"),
                               (e2, "Silhouette", "Silhouette score vs. K")]:
        f = px.line(elbow, x="K", y=metric, markers=True)
        f.add_vline(x=k, line_dash="dash", line_color="grey", annotation_text=f"K = {k}")
        f.update_traces(line=dict(color=COLORS[POSITIVE], width=3))
        f.update_xaxes(dtick=1)
        with col:
            show_chart(style(f, title, height=340))
    st.caption("Look for the 'elbow' where inertia stops dropping sharply, and for a K with a "
               "relatively high silhouette. The two charts often disagree — use them as guides, "
               "then pick the K whose clusters make the most sense to describe.")

    # ---- sizes + silhouette by cluster -----------------------------------------
    sizes = pd.Series(labels).value_counts().sort_index()
    size_df = pd.DataFrame({"Cluster": [names[c] for c in sizes.index], "Films": sizes.values,
                            "Share": sizes.values / len(labels),
                            "Silhouette": result["silhouette_by_cluster"].reindex(sizes.index).values})
    s1, s2 = st.columns(2)
    with s1:
        f = px.bar(size_df, x="Films", y="Cluster", orientation="h", text=size_df["Share"].map("{:.1%}".format),
                   category_orders={"Cluster": order})
        f.update_traces(marker_color=COLORS[POSITIVE]).update_yaxes(title=None, autorange="reversed")
        show_chart(style(f, "Cluster sizes", height=340))
    with s2:
        f = px.bar(size_df, x="Silhouette", y="Cluster", orientation="h",
                   text=size_df["Silhouette"].map("{:.2f}".format), category_orders={"Cluster": order})
        f.update_traces(marker_color="#3A6EA5").update_yaxes(title=None, autorange="reversed")
        show_chart(style(f, "Average silhouette by cluster", height=340))

    # ---- profiles ----------------------------------------------------------------
    st.subheader("Cluster profiles")
    extra = st.checkbox("Also show the release rate of each cluster (not used to build the clusters)",
                        value=False, key="km_show_rate")
    key_feats = list(feats) + [f for f in CLUSTER_CANDIDATES if f not in feats]
    profile = df[key_feats].groupby(labels).mean()
    profile.columns = [_label(c) + (" •" if c in feats else "") for c in profile.columns]
    profile.insert(0, "Films", sizes)
    profile.insert(0, "Cluster", [names[c] for c in profile.index])
    profile["Most common genre"] = df.groupby(labels)["primary_genre"].agg(lambda s: s.mode().iat[0])
    profile["Most common origin"] = df.groupby(labels)["origin_country_first"].agg(
        lambda s: s.mode().iat[0] if s.notna().any() else "Unknown")
    if extra:
        profile["Release rate"] = (df[TARGET] == POSITIVE).groupby(labels).mean()
    fmt = {c: "{:.2f}" for c in profile.columns if c not in ("Cluster", "Films", "Most common genre",
                                                              "Most common origin", "Release rate")}
    fmt.update({"Films": "{:,}", "Release rate": "{:.1%}"})
    show_table(profile.reset_index(drop=True).style.format(fmt))
    st.caption("• = used for clustering. Binary (0/1) columns show the share of films in the cluster.")

    zfig = px.imshow(z[list(feats)].rename(index=names, columns=_label), aspect="auto",
                     color_continuous_scale="RdBu_r", zmin=-2, zmax=2, text_auto=".1f")
    zfig.update_coloraxes(colorbar_title="SD from avg")
    show_chart(style(zfig, "What sets each cluster apart (standard deviations from the dataset average)",
                     height=max(300, 70 * k + 120)))

    # ---- archetype cards -------------------------------------------------------------
    st.subheader("Archetypes")
    st.caption("Names are generated from each cluster's most distinctive features. They describe "
               "patterns in the data; they do not say which films will or should be released.")
    for c in sorted(descriptions):
        with st.expander(f"{descriptions[c]['name']} — {sizes[c]:,} films ({sizes[c] / len(labels):.1%})"):
            for t in descriptions[c]["traits"]:
                st.markdown(f"- {t}")

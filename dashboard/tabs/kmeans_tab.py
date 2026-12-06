"""Tab: K-Means release-path archetypes (kmeans_archetypes.ipynb)."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.cached import get_path_data
from src.clustering import (
    NOTEBOOK_NAMES, describe_clusters, describe_loadings, elbow_table, fit_kmeans, overall_silhouette, pca_2d, prepare_matrix,
    silhouette_by_cluster,
)
from src.config import CLUSTER_CANDIDATES, CLUSTER_DEFAULTS, CLUSTER_K_DEFAULT, COLORS, PATH_LABELS, POSITIVE
from src.plots import style
from src.ui import show_chart, show_table


@st.cache_data(show_spinner="Computing inertia and silhouette for K = 2 to 10…")
def _elbow(_df, features, standardize, winsorize):
    _, matrix = prepare_matrix(_df, list(features), standardize, winsorize)
    return elbow_table(matrix)


@st.cache_data(show_spinner="Clustering ~95,000 films…")
def _cluster(_df, features, standardize, winsorize, k):
    processed, matrix = prepare_matrix(_df, list(features), standardize, winsorize)
    km = fit_kmeans(matrix, k)
    coords, var, loadings = pca_2d(matrix, list(features))
    return dict(labels=km.labels_, inertia=km.inertia_, processed=processed,
                silhouette=overall_silhouette(matrix, km.labels_), coords=coords, variance=var,
                loadings=loadings, silhouette_by_cluster=silhouette_by_cluster(matrix, km.labels_))


def _label(f):
    return PATH_LABELS.get(f, f)


def notebook_archetype_shares():
    """[(slide name, share)] for the notebook's clustering, in the slides' order."""
    df = get_path_data()
    res = _cluster(df, tuple(CLUSTER_DEFAULTS), True, False, CLUSTER_K_DEFAULT)
    desc, _ = describe_clusters(res["processed"], res["labels"], list(CLUSTER_DEFAULTS))
    share = pd.Series(res["labels"]).value_counts(normalize=True)
    by_name = {d["name"].split(": ", 1)[1]: share[c] for c, d in desc.items()}
    return [(n, by_name[n]) for n in NOTEBOOK_NAMES if n in by_name]


SLIDE_FINDINGS = [
    "US-only fell from about 70% of U.S. releases (2000 to 2014) to about 36% by 2026.",
    "Global release + fast digital did not exist before 2015; it is now about 30% of U.S. releases, with digital "
    "arriving about 25 days after theaters.",
    "The festival-launched share roughly doubled, to about 18%.",
]


def render():
    df = get_path_data()
    st.header("K-Means: release-path archetypes")
    st.info(f"Every film with a U.S. theatrical release on or before 1 Oct 2026 (**{len(df):,} films**) is described "
            "by *how* it reached the market: how many countries it opened in, how long the U.S. waited after its "
            "first release, whether its home market or a festival came first, and how digital fits in. Clusters are "
            "**descriptive** groupings.")

    c1, c2, c3 = st.columns([2.4, 1.2, 1.2])
    features = c1.multiselect("Clustering features (choose 2 to 6)", CLUSTER_CANDIDATES, default=CLUSTER_DEFAULTS,
                              format_func=_label, key="km_features")
    k = c2.slider("Number of clusters (K)", 2, 10, CLUSTER_K_DEFAULT, key="km_k")
    scaling = c3.radio("Feature scaling", ["Standardized", "Raw"], key="km_scaling",
                       help="Standardized gives every feature equal weight (the notebook's choice).")
    winsorize = st.checkbox("Limit extreme values to the 1st to 99th percentile", value=False, key="km_wins")
    if not 2 <= len(features) <= 6:
        st.warning("Please select between 2 and 6 features to continue.")
        return
    standardize = scaling == "Standardized"
    feats = tuple(f for f in CLUSTER_CANDIDATES if f in features)
    is_notebook = feats == tuple(CLUSTER_DEFAULTS) and k == CLUSTER_K_DEFAULT and standardize and not winsorize
    if is_notebook:
        st.success("These are the notebook's settings: all six path features, standardized, K = 5.")

    res = _cluster(df, feats, standardize, winsorize, k)
    labels, processed = res["labels"], res["processed"]
    descriptions, z = describe_clusters(processed, labels, list(feats))
    names = {c: d["name"] for c, d in descriptions.items()}
    cluster_names = pd.Series(labels).map(names)
    order = [names[c] for c in sorted(names)]
    sizes = pd.Series(labels).value_counts().sort_index()

    m = st.columns(4)
    m[0].metric("Films clustered", f"{len(df):,}")
    m[1].metric("Clusters (K)", k)
    m[2].metric("Silhouette (10,000-film sample)", f"{res['silhouette']:.2f}",
                help="From −1 to 1; higher means tighter, better-separated clusters.")
    m[3].metric("Inertia", f"{res['inertia']:,.0f}", help="Within-cluster sum of squares (lower = tighter).")

    # ---- choosing K ---------------------------------------------------------------
    st.subheader("Choosing K")
    elbow = _elbow(df, feats, standardize, winsorize)
    e1, e2 = st.columns(2)
    for col, metric, title in [(e1, "Inertia", "Elbow chart: inertia vs. K"),
                               (e2, "Silhouette", "Silhouette score vs. K")]:
        f = px.line(elbow, x="K", y=metric, markers=True)
        f.add_vline(x=k, line_dash="dash", line_color="grey")
        f.update_traces(line=dict(color=COLORS[POSITIVE], width=3))
        f.update_xaxes(dtick=1)
        with col:
            show_chart(style(f, title, height=340))
    st.caption("The notebook settled on K = 5: inertia stops dropping sharply there and the silhouette is near its "
               "peak (about 0.74), and five groups are easy to describe.")

    # ---- cluster map + PCA loadings ----------------------------------------------------
    st.subheader("Cluster map (PCA projection)")
    plot_df = pd.DataFrame({"Cluster": cluster_names, "x": res["coords"][:, 0], "y": res["coords"][:, 1]})
    sample = plot_df.sample(min(6000, len(plot_df)), random_state=42)
    var = res["variance"]
    fig = px.scatter(sample, x="x", y="y", color="Cluster", opacity=0.55, category_orders={"Cluster": order},
                     labels={"x": f"PC1 ({var[0]:.0%} of variance)", "y": f"PC2 ({var[1]:.0%} of variance)"})
    fig.update_traces(marker=dict(size=6))
    show_chart(style(fig, "Films coloured by cluster (random sample of 6,000)", height=480))

    loadings = res["loadings"]
    words = describe_loadings(loadings)
    l, r = st.columns([1, 1.5])
    with l:
        lf = px.imshow(loadings.rename(index=_label), text_auto=".2f", color_continuous_scale="RdBu_r",
                       zmin=-1, zmax=1, aspect="auto")
        lf.update_coloraxes(showscale=False)
        lf.update_traces(hovertemplate="%{y} · %{x}: %{z:.2f}<extra></extra>")
        show_chart(style(lf, "PCA loadings", height=320))
    with r:
        st.markdown("**How to read the two components**")
        for pc, i in [("PC1", 0), ("PC2", 1)]:
            w = words[pc]
            st.markdown(f"**{pc}** ({var[i]:.0%} of the variance; driven by {w['drivers']}).  \n"
                        f"*High {pc}:* films that {w['high']}.  \n"
                        f"*Low {pc}:* films that {w['low']}.")
        st.caption("A loading is how strongly a (standardized) feature moves along a component; its sign says which "
                   "direction. Features with |loading| below 0.30 are left out of the sentences.")

    # ---- sizes, profiles ------------------------------------------------------------
    st.subheader("Archetype profiles")
    raw = df.assign(Cluster=cluster_names.values)
    prof = raw.groupby("Cluster").agg(
        Films=("tmdb_id", "size"), countries=("n_countries_released", "median"),
        days=("days_first_to_us", "median"), home=("home_before_us", "mean"), fest=("festival_first", "mean"),
        dig_first=("digital_first_us", "mean"), has_dig=("has_us_digital_date", "mean"),
        year=("us_release_year", "median")).reindex(order).reset_index()
    prof.insert(2, "Share", prof["Films"] / prof["Films"].sum())
    prof.columns = ["Archetype", "Films", "Share", "Median countries", "Median days first → U.S.",
                    "Home market first", "Festival first", "U.S. digital before theaters", "Has U.S. digital date",
                    "Median U.S. release year"]
    show_table(prof.style.format({"Films": "{:,}", "Share": "{:.1%}", "Median countries": "{:.0f}",
                                  "Median days first → U.S.": "{:.0f}", "Home market first": "{:.1%}",
                                  "Festival first": "{:.1%}", "U.S. digital before theaters": "{:.1%}",
                                  "Has U.S. digital date": "{:.1%}", "Median U.S. release year": "{:.0f}"},
                                 na_rep="n/a"))
    st.caption("The 0/1 features are shown as the share of films in the archetype.")

    s1, s2 = st.columns(2)
    with s1:
        f = px.bar(prof, x="Films", y="Archetype", orientation="h", text=prof["Share"].map("{:.1%}".format),
                   category_orders={"Archetype": order})
        f.update_traces(marker_color=COLORS[POSITIVE], hovertemplate="%{y}: %{x:,} films<extra></extra>")
        f.update_yaxes(title=None, autorange="reversed")
        show_chart(style(f, "Archetype sizes", height=340))
    with s2:
        sil = res["silhouette_by_cluster"].reindex(sizes.index)
        sdf = pd.DataFrame({"Archetype": [names[c] for c in sizes.index], "Silhouette": sil.values})
        f = px.bar(sdf, x="Silhouette", y="Archetype", orientation="h", text=sdf["Silhouette"].map("{:.2f}".format),
                   category_orders={"Archetype": order})
        f.update_traces(marker_color="#3A6EA5")
        f.update_yaxes(title=None, autorange="reversed")
        show_chart(style(f, "Average silhouette by archetype", height=340))

    zfig = px.imshow(z[list(feats)].rename(index=names, columns=_label), aspect="auto",
                     color_continuous_scale="RdBu_r", zmin=-2, zmax=2, text_auto=".2f")
    zfig.update_coloraxes(colorbar_title="SD from avg")
    show_chart(style(zfig, "What sets each archetype apart (standard deviations from the average)",
                     height=max(300, 70 * k + 120)))

    # ---- mix over time --------------------------------------------------------------
    share = pd.crosstab(raw["us_release_year"], raw["Cluster"], normalize="index").loc[2000:2026]
    sf = px.area(share.reset_index().melt(id_vars="us_release_year", var_name="Archetype", value_name="Share"),
                 x="us_release_year", y="Share", color="Archetype", category_orders={"Archetype": order})
    sf.update_traces(hovertemplate="%{x}: %{y:.1%}<extra></extra>")
    sf.update_xaxes(title="U.S. release year")
    sf.update_yaxes(title="Share of U.S. releases", range=[0, 1], tickformat=".0%")
    show_chart(style(sf, "How the mix of release paths has shifted (2000 to 2026)", height=420))

    st.subheader("Key findings (from the slides)")
    with st.container(border=True):
        for line in SLIDE_FINDINGS:
            st.markdown(f"- {line}")
    st.caption("Read these off the chart above (with the notebook's settings).")

    st.subheader("Archetypes")
    for c in sorted(descriptions):
        with st.expander(f"{descriptions[c]['name']}: {sizes[c]:,} films ({sizes[c] / len(labels):.1%})"):
            for t in descriptions[c]["traits"]:
                st.markdown(f"- {t}")

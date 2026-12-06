"""Tab: Exploratory data analysis with interactive filters."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import gaussian_kde

from src.config import COLORS, FEATURE_LABELS, NEGATIVE, POSITIVE, TARGET, TARGET_BINARY
from src.plots import style
from src.ui import show_chart

COLOR_MAP = {POSITIVE: COLORS[POSITIVE], NEGATIVE: COLORS[NEGATIVE]}
# Two-colour scale for "number of films": light sand (few films) -> deep teal (many films)
COUNT_SCALE = [[0, "#F4D58D"], [1, "#0B6E69"]]
CORR_FEATURES = ["runtime_tmdb", "n_festivals", "n_genres", "is_english", "n_directors", "n_writers",
                 "n_producers", "is_us_production", "is_documentary", "premiere_year"]


def rate_table(data, col, min_films=1):
    g = data.groupby(col)[TARGET_BINARY].agg(Films="size", Released="sum").reset_index()
    g["Release rate"] = g["Released"] / g["Films"]
    return g[g["Films"] >= min_films]


def rate_bar(table, col, overall, title, height=None, label=None):
    """Horizontal release-rate bars, coloured on a two-colour scale by number of films."""
    table = table.sort_values("Release rate")
    fig = px.bar(table, x="Release rate", y=col, orientation="h", color="Films",
                 color_continuous_scale=COUNT_SCALE, text=table["Release rate"].map("{:.1%}".format),
                 hover_data={"Films": ":,", "Released": ":,", "Release rate": ":.1%", col: True})
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.add_vline(x=overall, line_dash="dash", line_color="grey")
    fig.add_annotation(x=overall, y=1, yref="paper", yanchor="bottom", xanchor="left", xshift=4, showarrow=False,
                       text=f"all films {overall:.1%}")
    fig.update_coloraxes(colorbar=dict(title="Films", thickness=12))
    fig.update_xaxes(title="Share of films receiving a U.S. theatrical release within 2 years", tickformat=".0%",
                     rangemode="tozero",
                     range=[0, min(1.05, table["Release rate"].max() * 1.18 + 0.02)])
    fig.update_yaxes(title=label)
    return style(fig, title, height or max(340, 26 * len(table) + 120))


def class_share_bars(data, column, edges, labels, title, xlabel):
    """Side-by-side bars: % of released vs. % of not-released films in each bucket.
    Hover shows the percentage AND count for both groups."""
    bucket = pd.cut(data[column], bins=edges, labels=labels, right=False)
    counts = pd.crosstab(bucket, data[TARGET]).reindex(columns=[NEGATIVE, POSITIVE], fill_value=0)
    pct = counts / counts.sum() * 100
    fig = go.Figure()
    for cls in [NEGATIVE, POSITIVE]:
        fig.add_trace(go.Bar(
            x=[str(i) for i in pct.index], y=pct[cls], name=cls, marker_color=COLORS[cls],
            customdata=counts[cls], hovertemplate=f"{cls}: %{{y:.1f}}% (%{{customdata:,}} films)<extra></extra>"))
    fig.update_layout(barmode="group", hovermode="x unified", bargap=0.15)
    fig.update_xaxes(title=xlabel, type="category")
    fig.update_yaxes(title="% of films in each group")
    return style(fig, title, 360)


def _filters(df):
    with st.expander("🔎 Filters", expanded=True):
        r1 = st.columns(3)
        status = r1[0].multiselect("Release status", [POSITIVE, NEGATIVE], key="eda_status")
        genres = r1[1].multiselect("Primary genre", sorted(df["primary_genre"].dropna().unique()), key="eda_genre")
        groups = r1[2].multiselect("Festival group", sorted(df["festival_group"].unique()), key="eda_group")
        r2 = st.columns(3)
        countries = r2[0].multiselect("Origin country (first listed)",
                                      df["origin_name"].value_counts().index.tolist(), key="eda_country")
        langs = r2[1].multiselect("Original language", df["language_name"].value_counts().index.tolist(),
                                  key="eda_lang")
        lo, hi = int(df["premiere_year"].min()), int(df["premiere_year"].max())
        years = r2[2].slider("Premiere year", lo, hi, (lo, hi), key="eda_years")
        st.caption(f"Leave a box empty to include everything. **{POSITIVE}** means a U.S. theatrical release within "
                   "two years of the film's first festival (the target both models predict).")
    mask = df["premiere_year"].between(*years)
    for col, chosen in [(TARGET, status), ("primary_genre", genres), ("festival_group", groups),
                        ("origin_name", countries), ("language_name", langs)]:
        if chosen:
            mask &= df[col].isin(chosen)
    return df[mask].copy()


def render(df):
    st.header("Exploratory data analysis")
    data = _filters(df)
    if data.empty:
        st.warning("No films match these filters. Widen the selection to see charts.")
        return
    total, released = len(data), int(data[TARGET_BINARY].sum())
    overall = released / total

    c = st.columns(4)
    c[0].metric("Total films", f"{total:,}", help=f"{total / len(df):.0%} of the full dataset")
    c[1].metric("Released within 2 years", f"{released:,}")
    c[2].metric("Not released", f"{total - released:,}")
    c[3].metric("Release rate", f"{overall:.1%}",
                delta=f"{(overall - df[TARGET_BINARY].mean()) * 100:+.1f} pts vs. all films")

    # ---- outcomes and festival exposure (slide 4) ---------------------------------
    st.subheader("Release outcomes and festival exposure")
    l, r = st.columns(2)
    with l:
        counts = data[TARGET].value_counts().reindex([POSITIVE, NEGATIVE]).fillna(0)
        fig = go.Figure(go.Bar(x=counts.index, y=counts.values, marker_color=[COLORS[POSITIVE], COLORS[NEGATIVE]],
                               text=[f"{int(v):,}" for v in counts.values], textposition="outside",
                               hovertemplate="%{x}: %{y:,} films<extra></extra>"))
        fig.update_yaxes(title="Number of films", range=[0, counts.max() * 1.15])
        show_chart(style(fig, "U.S. theatrical release outcomes", 380))
    with r:
        fig = px.box(data, x=TARGET, y="n_festivals", color=TARGET, color_discrete_map=COLOR_MAP,
                     category_orders={TARGET: [POSITIVE, NEGATIVE]})
        fig.update_layout(showlegend=False)
        fig.update_xaxes(title="U.S. theatrical release within 2 years")
        fig.update_yaxes(title="Number of film festivals")
        show_chart(style(fig, "Does festival exposure influence U.S. release?", 380))

    # ---- festival group and genre (slide 5) ---------------------------------------
    st.subheader("Festival and genre")
    show_chart(rate_bar(rate_table(data, "festival_group"), "festival_group", overall,
                        "U.S. theatrical release rate by festival group (first festival)", label=None))
    st.caption("Festival group = the film's first festival if it is one of the 19 most common first festivals, "
               "otherwise \"Other\" (as in the slides).")
    min_g = st.slider("Minimum films per genre", 1, 200, 30, key="eda_min_genre")
    genre = rate_table(data[data["primary_genre"] != "Unknown"], "primary_genre", min_g)
    show_chart(rate_bar(genre, "primary_genre", overall,
                        "U.S. theatrical release rate by genre (colour = number of films)"))

    # ---- time to U.S. theaters (slide 5) --------------------------------------------
    rel = data[data[TARGET_BINARY] == 1].copy()
    rel["months"] = (pd.to_datetime(rel["us_theatrical"]) - pd.to_datetime(rel["first_festival_date"])).dt.days / 30.44
    rel = rel[rel["months"].between(0, 24)]
    fig = go.Figure()
    grid = np.linspace(0, 24, 241)
    for flag, name, color in [(0, "Non-English", COLORS[NEGATIVE]), (1, "English", COLORS[POSITIVE])]:
        months = rel.loc[rel["is_english"] == flag, "months"]
        if len(months) > 5:
            density = gaussian_kde(months)(grid)
            fig.add_trace(go.Scatter(x=grid, y=density, mode="lines", name=f"{name} ({len(months):,} films)",
                                     line=dict(color=color, width=3),
                                     hovertemplate=f"{name}: %{{y:.2f}} at %{{x:.2f}} months<extra></extra>"))
    fig.update_xaxes(title="Months after first film festival", range=[0, 24])
    fig.update_yaxes(title="Density")
    show_chart(style(fig, "Time to reach U.S. theaters: English vs. non-English films", 380))
    st.caption("Released films only. English-language films often reach U.S. theaters within a month or two of "
               "their first festival; non-English films typically take longer, peaking around eight months.")

    # ---- country & language -------------------------------------------------------------
    st.subheader("Origin country and language")
    top_n = st.slider("Show the top N by number of films", 5, 30, 15, key="eda_topn")
    o1, o2 = st.columns(2)
    for widget, col, label in [(o1, "origin_name", "origin country"), (o2, "language_name", "original language")]:
        t = rate_table(data, col).nlargest(top_n, "Films")
        with widget:
            show_chart(rate_bar(t, col, overall, f"Release rate by {label}"))
    st.caption("Bars show the release rate; colour shows how many films are behind it. Pale bars rest on few "
               "films and are noisy. Hover for exact counts.")

    # ---- trends -------------------------------------------------------------------------
    st.subheader("Trends over time (by premiere year)")
    yearly = data.groupby(["premiere_year", TARGET]).size().reset_index(name="Films")
    t1, t2 = st.columns(2)
    with t1:
        fig = px.bar(yearly, x="premiere_year", y="Films", color=TARGET, color_discrete_map=COLOR_MAP,
                     category_orders={TARGET: [POSITIVE, NEGATIVE]})
        fig.update_traces(hovertemplate="%{x}: %{y:,} films<extra></extra>")
        fig.update_xaxes(title="Premiere year")
        show_chart(style(fig, "Films per year", 400))
    with t2:
        min_y = st.slider("Minimum films per year (hides noisy years)", 1, 100, 20, key="eda_min_year")
        yr = rate_table(data, "premiere_year", min_y)
        fig = px.line(yr, x="premiere_year", y="Release rate", markers=True,
                      hover_data={"Films": ":,", "Release rate": ":.1%"})
        fig.update_traces(line=dict(color=COLORS[POSITIVE], width=3))
        fig.update_yaxes(rangemode="tozero", tickformat=".0%")
        fig.update_xaxes(title="Premiere year")
        show_chart(style(fig, "Release rate per year", 400))
    st.caption("The drop in recent years is partly mechanical: films that premiered lately have had less time to "
               "reach U.S. theaters, and streaming has replaced many theatrical releases.")

    # ---- distributions -------------------------------------------------------------------
    st.subheader("Distributions: released vs. not released")
    st.caption("Each colour sums to 100%, so the shapes can be compared even though there are many more unreleased "
               "films. Hover a bar to see both groups' percentages and counts.")
    cols = st.columns(3)
    rt_edges = list(range(0, 241, 15)) + [10_000]
    rt_labels = [f"{a}–{b - 1}" for a, b in zip(rt_edges[:-2], rt_edges[1:-1])] + ["240+"]
    specs = [
        ("runtime_tmdb", rt_edges, rt_labels, "Runtime", "Runtime (minutes)"),
        ("n_festivals", list(range(1, 11)) + [10_000], [str(i) for i in range(1, 10)] + ["10+"],
         "Number of festivals", "Number of festivals"),
        ("n_countries", list(range(1, 7)) + [10_000], [str(i) for i in range(1, 6)] + ["6+"],
         "Number of origin countries", "Number of origin countries"),
    ]
    for col, (column, edges, labels, title, xlabel) in zip(cols, specs):
        with col:
            show_chart(class_share_bars(data, column, edges, labels, f"Distribution of {title.lower()}", xlabel))

    # ---- relationships ----------------------------------------------------------------------
    st.subheader("Film characteristics vs. release outcome")
    r1, r2 = st.columns(2)
    with r1:
        corr = data[CORR_FEATURES].corrwith(data[TARGET_BINARY]).dropna().sort_values()
        corr_df = pd.DataFrame({"Feature": [FEATURE_LABELS.get(f, f) for f in corr.index],
                                "Correlation": corr.values.round(2)})
        fig = px.bar(corr_df, x="Correlation", y="Feature", orientation="h", color="Correlation",
                     color_continuous_scale="RdBu", range_color=[-0.5, 0.5],
                     text=corr_df["Correlation"].map("{:.2f}".format))
        fig.update_traces(textposition="outside", cliponaxis=False,
                          hovertemplate="%{y}: %{x:.2f}<extra></extra>")
        fig.update_layout(coloraxis_showscale=False)
        fig.update_yaxes(title=None)
        show_chart(style(fig, "Correlation with being released", 400))
    with r2:
        feats = [f for f in CORR_FEATURES if data[f].nunique() > 2]
        feat = st.selectbox("Explore a characteristic", feats, format_func=lambda f: FEATURE_LABELS.get(f, f),
                            key="eda_feat")
        series = data[feat].dropna()
        capped = series.clip(upper=series.quantile(0.99))
        if capped.nunique() <= 15:
            bins = capped.astype(int).astype(str)
            order = sorted(bins.unique(), key=int)
        else:
            cut = pd.qcut(capped, q=10, duplicates="drop", precision=0)
            bins = cut.astype(str)
            order = [str(i) for i in cut.cat.categories]
        tmp = pd.DataFrame({"bin": bins, TARGET_BINARY: data.loc[series.index, TARGET_BINARY]})
        bt = rate_table(tmp, "bin").set_index("bin").reindex(order).dropna().reset_index()
        fig = px.bar(bt, x="bin", y="Release rate", text=bt["Release rate"].map("{:.1%}".format),
                     hover_data={"Films": ":,", "Release rate": ":.1%"})
        fig.update_traces(marker_color=COLORS[POSITIVE], textposition="outside", cliponaxis=False)
        fig.update_yaxes(rangemode="tozero", tickformat=".0%")
        fig.update_xaxes(title=FEATURE_LABELS.get(feat, feat) + " (top 1% grouped into the last bin)", type="category")
        show_chart(style(fig, f"Release rate by {FEATURE_LABELS.get(feat, feat).lower()}", 400))

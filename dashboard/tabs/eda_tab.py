"""Tab 1: Exploratory data analysis with interactive filters."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import (
    COLORS, FEATURE_LABELS, NEGATIVE, NUMERIC_FEATURES, POSITIVE, TARGET, TARGET_BINARY,
)
from src.plots import style
from src.ui import show_chart

CAT_COLS = ["primary_genre", "festival_group", "original_language", "origin_country_first"]
COLOR_MAP = {POSITIVE: COLORS[POSITIVE], NEGATIVE: COLORS[NEGATIVE]}


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def rate_table(data, col, min_films=1):
    """Films, released films and release rate for each value of `col`."""
    g = data.groupby(col)[TARGET_BINARY].agg(Films="size", Released="sum").reset_index()
    g["Release rate"] = g["Released"] / g["Films"]
    return g[g["Films"] >= min_films]


def rate_bar(table, col, overall, title, height=None):
    table = table.sort_values("Release rate")
    fig = px.bar(table, x="Release rate", y=col, orientation="h",
                 text=table["Release rate"].map("{:.0%}".format),
                 hover_data={"Films": ":,", "Released": ":,", "Release rate": ":.1%"})
    fig.update_traces(marker_color=COLORS[POSITIVE], textposition="outside", cliponaxis=False)
    fig.add_vline(x=overall, line_dash="dash", line_color="grey",
                  annotation_text=f"overall {overall:.0%}", annotation_position="top")
    fig.update_xaxes(tickformat=".0%", rangemode="tozero")
    fig.update_yaxes(title=None)
    return style(fig, title, height or max(320, 28 * len(table) + 100))


def _cap(series, upper):
    return series.clip(upper=upper)


def _filters(df):
    """Filter widgets. An empty selection means 'no filter' (everything)."""
    with st.expander("🔎 Filters", expanded=True):
        r1 = st.columns(3)
        status = r1[0].multiselect("Release status", [POSITIVE, NEGATIVE], key="eda_status")
        genres = r1[1].multiselect("Primary genre", sorted(df["primary_genre"].dropna().unique()),
                                   key="eda_genre")
        groups = r1[2].multiselect("Festival group", sorted(df["festival_group"].unique()),
                                   key="eda_group")
        r2 = st.columns(3)
        countries = r2[0].multiselect(
            "Origin country (first listed)",
            df["origin_country_first"].value_counts().index.tolist(), key="eda_country")
        langs = r2[1].multiselect("Original language", df["original_language"].value_counts().index.tolist(),
                                  key="eda_lang")
        lo, hi = int(df["premiere_year"].min()), int(df["premiere_year"].max())
        years = r2[2].slider("Premiere year", lo, hi, (lo, hi), key="eda_years")
        st.caption("Leave a box empty to include everything. “Release year” in this dashboard is "
                   "the film's **premiere year**.")

    mask = df["premiere_year"].between(*years)
    for col, chosen in [(TARGET, status), ("primary_genre", genres), ("festival_group", groups),
                        ("origin_country_first", countries), ("original_language", langs)]:
        if chosen:
            mask &= df[col].isin(chosen)
    out = df[mask].copy()
    for col in CAT_COLS:
        out[col] = out[col].fillna("Unknown")
    return out


# ----------------------------------------------------------------------------
# Main render
# ----------------------------------------------------------------------------
def render(df):
    st.header("Exploratory data analysis")
    data = _filters(df)
    if data.empty:
        st.warning("No films match these filters. Widen the selection to see charts.")
        return

    total = len(data)
    released = int(data[TARGET_BINARY].sum())
    overall = released / total

    # ---- summary cards -----------------------------------------------------
    c = st.columns(4)
    c[0].metric("Total films", f"{total:,}", help=f"{total / len(df):.0%} of the full dataset")
    c[1].metric("Released (U.S. theatrical)", f"{released:,}")
    c[2].metric("Not released", f"{total - released:,}")
    c[3].metric("Release rate", f"{overall:.1%}",
                delta=f"{(overall - df[TARGET_BINARY].mean()) * 100:+.1f} pts vs. all films")

    # ---- outcome + genre/festival -------------------------------------------
    st.subheader("Release outcome")
    left, right = st.columns([1, 2])
    with left:
        fig = px.pie(data, names=TARGET, hole=0.55, color=TARGET, color_discrete_map=COLOR_MAP)
        fig.update_traces(textinfo="percent+value", sort=False)
        show_chart(style(fig, "Released vs. not released", 360))
    with right:
        min_g = st.slider("Minimum films per genre", 1, 200, 30, key="eda_min_genre")
        show_chart(rate_bar(rate_table(data, "primary_genre", min_g), "primary_genre", overall,
                            "U.S. theatrical release rate by primary genre"))

    f1, f2 = st.columns(2)
    with f1:
        show_chart(rate_bar(rate_table(data, "festival_group"), "festival_group", overall,
                            "Release rate by festival group (first festival)", 340))
    with f2:
        pivot = data.pivot_table(index="primary_genre", columns="festival_group",
                                 values=TARGET_BINARY, aggfunc="mean")
        top_genres = data["primary_genre"].value_counts().head(10).index
        pivot = pivot.loc[[g for g in top_genres if g in pivot.index]]
        fig = px.imshow(pivot, text_auto=".0%", aspect="auto", color_continuous_scale="Teal")
        fig.update_coloraxes(colorbar_tickformat=".0%", colorbar_title="Release rate")
        fig.update_xaxes(title=None, tickangle=-20)
        fig.update_yaxes(title=None)
        show_chart(style(fig, "Release rate: top-10 genres × festival group", 340))

    # ---- country + language -----------------------------------------------------
    st.subheader("Origin country and language")
    o1, o2 = st.columns(2)
    top_n = st.slider("Show the top N by number of films", 5, 30, 15, key="eda_topn")
    for col_widget, col, label in [(o1, "origin_country_first", "origin country"),
                                   (o2, "original_language", "original language")]:
        t = rate_table(data, col)
        t = t.nlargest(top_n, "Films")
        with col_widget:
            fig = px.bar(t.sort_values("Films"), x="Films", y=col, orientation="h", color_discrete_sequence=["#B8C4CE"])
            fig.update_yaxes(title=None)
            show_chart(style(fig, f"Number of films by {label}", max(320, 26 * len(t) + 100)))
            show_chart(rate_bar(t, col, overall, f"Release rate by {label}"))
    st.caption("Release rate is shown for the same top-N groups. Groups with few films have noisy rates — "
               "hover to see counts.")

    # ---- trends ----------------------------------------------------------------------
    st.subheader("Trends over time (by premiere year)")
    yearly = data.groupby(["premiere_year", TARGET]).size().reset_index(name="Films")
    t1, t2 = st.columns(2)
    with t1:
        fig = px.bar(yearly, x="premiere_year", y="Films", color=TARGET, color_discrete_map=COLOR_MAP,
                     category_orders={TARGET: [POSITIVE, NEGATIVE]})
        fig.update_xaxes(title="Premiere year")
        show_chart(style(fig, "Films per year", 380))
    with t2:
        min_y = st.slider("Minimum films per year (hides noisy years)", 1, 100, 20, key="eda_min_year")
        yr = rate_table(data, "premiere_year", min_y)
        fig = px.line(yr, x="premiere_year", y="Release rate", markers=True,
                      hover_data={"Films": ":,", "Release rate": ":.1%"})
        fig.update_traces(line=dict(color=COLORS[POSITIVE], width=3))
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
        fig.update_xaxes(title="Premiere year")
        show_chart(style(fig, "Release rate per year", 380))

    # ---- distributions ----------------------------------------------------------------
    st.subheader("Distributions")
    mode = st.radio("Histogram scale", ["Number of films", "Percent within each group"],
                    horizontal=True, key="eda_hist_mode",
                    help="'Percent' compares the SHAPE of released vs. not-released films even though "
                         "there are more unreleased films.")
    norm = "percent" if mode.startswith("Percent") else None
    d = data.assign(Runtime=data["runtime_tmdb"].where(data["runtime_tmdb"] <= 240),
                    Festivals=_cap(data["n_festivals"], 10),
                    Countries=_cap(data["n_countries"], 6))
    cols = st.columns(3)
    for col, (name, xlabel, note, nbins) in zip(cols, [
            ("Runtime", "Runtime (minutes)", "Runtimes above 240 min hidden", 48),
            ("Festivals", "Number of festivals", "10 = 10 or more", 10),
            ("Countries", "Number of origin countries", "6 = 6 or more", 6)]):
        with col:
            fig = px.histogram(d.dropna(subset=[name]), x=name, color=TARGET, nbins=nbins,
                               barmode="overlay", opacity=0.7, histnorm=norm,
                               color_discrete_map=COLOR_MAP,
                               category_orders={TARGET: [NEGATIVE, POSITIVE]})
            fig.update_xaxes(title=f"{xlabel} ({note})")
            fig.update_yaxes(title="Percent" if norm else "Films")
            show_chart(style(fig, f"Distribution of {xlabel.lower()}", 340))

    # ---- relationships ------------------------------------------------------------------
    st.subheader("Film characteristics vs. release outcome")
    r1, r2 = st.columns(2)
    with r1:
        corr = data[NUMERIC_FEATURES].corrwith(data[TARGET_BINARY]).dropna().sort_values()
        corr_df = pd.DataFrame({"Feature": [FEATURE_LABELS[f] for f in corr.index],
                                "Correlation": corr.values})
        fig = px.bar(corr_df, x="Correlation", y="Feature", orientation="h",
                     color="Correlation", color_continuous_scale="RdBu", range_color=[-0.5, 0.5])
        fig.update_layout(coloraxis_showscale=False)
        fig.update_yaxes(title=None)
        show_chart(style(fig, "Correlation with being released", 380))
    with r2:
        feat = st.selectbox("Explore a characteristic", NUMERIC_FEATURES,
                            format_func=lambda f: FEATURE_LABELS[f], key="eda_feat")
        series = data[feat].dropna()
        capped = series.clip(upper=series.quantile(0.99))
        if capped.nunique() <= 15:
            bins = capped.astype(int).astype(str)
            order = sorted(bins.unique(), key=int)
        else:
            cut = pd.qcut(capped, q=10, duplicates="drop")
            bins = cut.astype(str)
            order = [str(i) for i in cut.cat.categories]
        tmp = pd.DataFrame({"bin": bins, TARGET_BINARY: data.loc[series.index, TARGET_BINARY]})
        bt = rate_table(tmp, "bin").set_index("bin").reindex(order).dropna().reset_index()
        fig = px.bar(bt, x="bin", y="Release rate", text=bt["Release rate"].map("{:.0%}".format),
                     hover_data={"Films": ":,", "Release rate": ":.1%"})
        fig.update_traces(marker_color=COLORS[POSITIVE], textposition="outside", cliponaxis=False)
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
        fig.update_xaxes(title=FEATURE_LABELS[feat] + " (top 1% grouped with the highest bin)", type="category")
        show_chart(style(fig, f"Release rate by {FEATURE_LABELS[feat].lower()}", 380))

    clip_hi = data[feat].quantile(0.99)
    box = data.assign(Value=data[feat].clip(upper=clip_hi))
    fig = px.box(box, x=TARGET, y="Value", color=TARGET, color_discrete_map=COLOR_MAP,
                 category_orders={TARGET: [POSITIVE, NEGATIVE]}, points=False)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title=None)
    fig.update_yaxes(title=FEATURE_LABELS[feat])
    show_chart(style(fig, f"{FEATURE_LABELS[feat]}: released vs. not released", 360))

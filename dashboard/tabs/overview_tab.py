"""Tab: Overview: the headline story, key findings, team and a scoreboard of the chosen models."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.cached import get_lr_chosen_pipe
from tabs import kmeans_tab

from src.config import COLORS, MODEL_COLORS, NEGATIVE, POSITIVE, TARGET_BINARY
from src.plots import style
from src.ui import TEAM, show_chart


def _segments(df):
    nf = df["n_festivals"]
    return [
        ("First festival: Sundance", df["festival_group"] == "Sundance Film Festival"),
        ("First festival: Toronto", df["festival_group"] == "Toronto International Film Festival"),
        ("First festival: Cannes", df["festival_group"] == "Cannes Film Festival"),
        ("First festival: Berlin", df["festival_group"] == "Berlin International Film Festival"),
        ("First festival: Busan", df["festival_group"] == "Busan International Film Festival"),
        ("First festival: other (not a top-19 festival)", df["festival_group"] == "Other"),
        ("Played 5 or more festivals", nf >= 5),
        ("Played 2 to 4 festivals", nf.between(2, 4)),
        ("Played 1 festival", nf == 1),
        ("English-language", df["is_english"] == 1),
        ("Non-English", df["is_english"] == 0),
        ("U.S. production", df["is_us_production"] == 1),
        ("Non-U.S. production", df["is_us_production"] == 0),
        ("Documentary", df["is_documentary"] == 1),
        ("Fiction (not documentary)", df["is_documentary"] == 0),
    ]


def _festival_odds():
    pipe = get_lr_chosen_pipe()
    names = [n.split("__", 1)[1] for n in pipe[:-1].get_feature_names_out()]
    coef = pd.Series(pipe[-1].coef_.ravel(), index=names)
    fest = coef[coef.index.str.startswith("fest_")].sort_values(ascending=False).head(3)
    return [(f[len("fest_"):].replace(" Film Festival", "").replace(" International", ""), np.exp(v))
            for f, v in fest.items()]


def _share(x):
    """Shares as on the slides: <1% for tiny groups, one decimal under 10%, whole percent otherwise."""
    if x < 0.01:
        return "<1%"
    return f"{x:.1%}" if x < 0.10 else f"{x:.0%}"


def render(df, lr, knn):
    overall = df[TARGET_BINARY].mean()
    st.header("The Reel Deal: From Film Festivals to the Big Screen")
    st.markdown("**Group 4:** " + " · ".join(TEAM))

    st.subheader("Executive summary")
    st.markdown(
        "**Problem.** Independent and international films face an increasingly complex path to U.S. theatrical "
        "distribution. We investigated which film characteristics and distribution strategies are associated with "
        "securing a U.S. theatrical release, and how different release pathways relate to box-office performance.  \n"
        "**Why it matters.** Understanding these patterns can help filmmakers, distributors and festival organizers "
        "make better decisions about festival participation, distribution strategy and theatrical release.")
    odds = _festival_odds()
    arche = kmeans_tab.notebook_archetype_shares()
    c = st.columns(3)
    with c[0].container(border=True):
        st.markdown("**Logistic regression**")
        st.markdown("Strongest festival associations with a U.S. theatrical release (adjusted odds ratios):  \n"
                    + "  \n".join(f"**{n}**: {o:.2f}×" for n, o in odds))
    with c[1].container(border=True):
        st.markdown("**K-Means**")
        st.markdown("Five release archetypes:  \n" + "  \n".join(f"**{n}**: {_share(sh)}" for n, sh in arche))
    with c[2].container(border=True):
        st.markdown("**KNN**")
        st.markdown(f"Improves on the majority-class baseline (balanced accuracy 50%) with a test balanced accuracy "
                    f"of **{knn['metrics']['Balanced accuracy']:.1%}**.")

    st.markdown(
        f"Of **{len(df):,} festival films**, **{overall:.1%}** got a **U.S. theatrical release "
        "within two years of their first festival**.")
    c = st.columns(4)
    c[0].metric("Festival films", f"{len(df):,}")
    c[1].metric(f"{POSITIVE} within 2 years", f"{int(df[TARGET_BINARY].sum()):,}")
    c[2].metric("Countries of origin", f"{df['origin_country_first'].nunique():,}")
    c[3].metric("Original languages", f"{df['original_language'].nunique():,}")

    st.subheader("Where release chances differ most")
    rows = [{"Segment": lab, "Films": int(m.sum()), "Release rate": df.loc[m, TARGET_BINARY].mean()}
            for lab, m in _segments(df) if m.sum()]
    seg = pd.DataFrame(rows)
    seg["Lift"] = seg["Release rate"] / overall
    sp = seg.iloc[::-1]
    fig = go.Figure(go.Bar(
        x=sp["Release rate"], y=sp["Segment"], orientation="h",
        marker_color=[COLORS[POSITIVE] if r >= overall else COLORS[NEGATIVE] for r in sp["Release rate"]],
        text=[f"{r:.1%}  ({l:.2f}×)" for r, l in zip(sp["Release rate"], sp["Lift"])], textposition="outside",
        cliponaxis=False, customdata=sp["Films"],
        hovertemplate="%{y}<br>release rate %{x:.1%}<br>%{customdata:,} films<extra></extra>"))
    fig.add_vline(x=overall, line_dash="dash", line_color="grey")
    fig.add_annotation(x=overall, y=1, yref="paper", yanchor="bottom", xanchor="left", xshift=4, showarrow=False,
                       text=f"all films {overall:.1%}")
    fig.update_xaxes(range=[0, min(1, seg["Release rate"].max() * 1.3)], title="Release rate within 2 years",
                     tickformat=".0%")
    fig.update_yaxes(title=None)
    show_chart(style(fig, "Release rate by segment (× = relative to all films)", height=520))
    top = seg.sort_values("Release rate", ascending=False).iloc[0]
    low = seg.sort_values("Release rate").iloc[0]
    st.info(f"**Biggest gap:** films in the segment *{top['Segment'].lower()}* were released at a rate of "
            f"{top['Release rate']:.1%}, against {low['Release rate']:.1%} for *{low['Segment'].lower()}* "
            f"({top['Release rate'] / max(low['Release rate'], 1e-9):.2f}× as often). These are raw correlations: "
            "segments overlap (most U.S. productions are in English), which is what the models untangle.")

    st.subheader("Chosen models on their held-out test sets")
    cols = st.columns(2)
    for col, model in zip(cols, [lr, knn]):
        m = model["metrics"]
        with col.container(border=True):
            st.markdown(f"<span style='color:{MODEL_COLORS[model['name']]};font-weight:700;font-size:1.1rem'>"
                        f"{model['name']}</span> · <small>{model['settings']}</small>", unsafe_allow_html=True)
            st.caption(f"Test films: {model['test_name']} ({len(model['y']):,})")
            k = st.columns(4)
            k[0].metric("ROC AUC", f"{m['ROC AUC']:.2f}")
            k[1].metric("PR AUC", f"{m['PR AUC']:.2f}")
            k[2].metric("Balanced acc.", f"{m['Balanced accuracy']:.1%}")
            k[3].metric("F1", f"{m['F1']:.1%}")
    st.caption("Each model's own tab explains why every setting was chosen; **Model Comparison** puts them head to "
               "head on the same films, and the **Predictor** scores any film you describe.")

    with st.expander("How to read this dashboard: methodology"):
        st.markdown(
            f"- **Target:** *{POSITIVE}* = a U.S. theatrical release within two years of the film's first festival "
            f"(`us_theatrical_within_2yrs`); otherwise *{NEGATIVE}*.\n"
            "- **Data:** film characteristics (runtime, genre, country of origin, language, premiere year, numbers of "
            "directors, writers and producers) merged with festival and distribution information; only films with a "
            "recorded first festival are kept. Films whose U.S. theatrical release came on or before their first "
            "festival, and films whose first festival was within two years of the 1 Oct 2026 snapshot, are excluded "
            "so every film has a complete two-year window.\n"
            "- **Indicators:** genres, the 40 most common first festivals, the 20 most common origin countries, and "
            "flags for documentary, English-language and U.S. production. Release dates and vote counts are never "
            "predictors; logistic regression also leaves out the lifetime festival count.\n"
            "- **Splits are by time**, so models are always tested on later films than they learned from: logistic "
            "regression by first-festival year (train ≤ 2018, validate 2019 to 2020, test 2021 to 2024); KNN by "
            "premiere year (train 2000 to 2018 with 5-fold CV, test 2019 to 2024).\n"
            "- **Imbalance:** releases are the minority, so we report PR AUC, ROC AUC, balanced accuracy, precision, "
            "recall and F1 rather than plain accuracy.\n"
            "- **K-Means** describes the release paths of ~95,000 U.S.-released films; it predicts nothing.")

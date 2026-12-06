"""Tab: K-Nearest Neighbors, over the tuning grid of knn_model.ipynb."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.cached import get_knn_cv, get_knn_index, knn_test_proba
from src.config import COLORS, NEGATIVE, POSITIVE, TARGET_BINARY
from src.modeling import CHOSEN_KNN, KNN_K_GRID, KNN_SPLIT_TEXT, all_metrics, split_summary
from src.plots import confusion_matrix_fig, pr_curve_fig, proba_hist_fig, roc_curve_fig, style
from src.ui import metric_cards, rationale, show_chart, show_table, tradeoff_message

CARDS = ["Balanced accuracy", "Precision", "Recall", "F1", "ROC AUC", "PR AUC"]
KEYS = {"k": "knn_k", "metric": "knn_metric", "weights": "knn_weights", "thr": "knn_threshold"}
LINE = {("euclidean", "uniform"): ("#3A6EA5", "solid"), ("euclidean", "distance"): ("#3A6EA5", "dash"),
        ("manhattan", "uniform"): ("#E4572E", "solid"), ("manhattan", "distance"): ("#E4572E", "dash")}


def chosen_result(df):
    idx = get_knn_index(df)
    y = df.loc[idx["test"], TARGET_BINARY]
    proba = knn_test_proba(df, **CHOSEN_KNN)
    return {"name": "KNN", "threshold": 0.5, "proba": proba, "index": idx["test"], "y": y,
            "metrics": all_metrics(y, proba, 0.5), "settings": "K = 5, Euclidean, uniform votes, standardized, "
            "threshold 0.50", "test_name": "premiere 2019–2024"}


def _load_chosen():
    st.session_state[KEYS["k"]] = CHOSEN_KNN["k"]
    st.session_state[KEYS["metric"]] = CHOSEN_KNN["metric"]
    st.session_state[KEYS["weights"]] = CHOSEN_KNN["weights"]
    st.session_state[KEYS["thr"]] = 0.5


def render(df):
    st.header("K-Nearest Neighbors")
    st.write("Predicts a **U.S. theatrical release within two years of the first festival** by comparing a film with "
             "films that had similar characteristics: the K most "
             "similar 2000–2018 films vote. Settings come from the notebook's tuning grid; tuning used 5-fold "
             "cross-validation on the training years only, and the scores below are on the **2019–2024 test "
             "films**.")
    idx = get_knn_index(df)
    cv = get_knn_cv()
    y_test = df.loc[idx["test"], TARGET_BINARY]

    with st.expander("Data split and modelling notes"):
        show_table(split_summary(df, idx, KNN_SPLIT_TEXT).style.format(
            {"Films": "{:,}", "Released within 2 yrs": "{:,}", "Release rate": "{:.1%}"}))
        st.markdown(
            "- **Time-based split on premiere year:** train 2000–2018, test 2019–2024 (premiere year is used only "
            "to split). Films before 2000 are not used.\n"
            "- 88 predictors: runtime, # festivals, # genres, # directors / writers / producers, U.S. production, "
            "English, documentary, plus genre, festival and origin-country indicators. All standardized, because "
            "KNN measures distance and unscaled runtime would swamp the 0/1 indicators.\n"
            "- Release dates and `vote_count` are excluded as leakage.")

    for k, v in [("k", CHOSEN_KNN["k"]), ("metric", CHOSEN_KNN["metric"]), ("weights", CHOSEN_KNN["weights"]),
                 ("thr", 0.5)]:
        st.session_state.setdefault(KEYS[k], v)
    c1, c2, c3, c4 = st.columns([1.5, 1, 1, 1.4])
    k = c1.select_slider("Number of neighbours (K)", options=KNN_K_GRID, key=KEYS["k"])
    metric = c2.radio("Distance metric", ["euclidean", "manhattan"], key=KEYS["metric"], format_func=str.title)
    weights = c3.radio("Voting", ["uniform", "distance"], key=KEYS["weights"], format_func=str.title,
                       help="Distance: closer neighbours count more.")
    threshold = c4.slider("Decision threshold", 0.05, 0.95, step=0.01, key=KEYS["thr"],
                          help="0.50 = majority vote (3 of 5 neighbours), as in the notebook.")

    proba = knn_test_proba(df, k, metric, weights)
    metrics = all_metrics(y_test, proba, threshold)
    chosen = chosen_result(df)
    is_chosen = (k, metric, weights) == tuple(CHOSEN_KNN.values()) and abs(threshold - 0.5) < 0.005
    if is_chosen:
        st.success("These are the **chosen model's** settings (used in Model Comparison and the Predictor).")
    else:
        st.button("↺ Load the chosen model's settings", on_click=_load_chosen, key="knn_load_chosen")

    row = cv[(cv["k"] == k) & (cv["metric"] == metric) & (cv["weights"] == weights)].iloc[0]
    metric_cards(metrics, CARDS, None if is_chosen else chosen["metrics"])
    st.caption(f"Cross-validated balanced accuracy for these settings (training years, used for tuning): "
               f"**{row['cv_balanced_accuracy']:.1%}** ± {row['cv_std'] * 100:.1f} pts.")
    st.info(tradeoff_message(metrics, threshold, "test"))

    left, right = st.columns(2)
    with left:
        show_chart(confusion_matrix_fig(metrics["confusion_matrix"], "Confusion matrix (2019–2024 test films)"))
    with right:
        show_chart(pr_curve_fig(("KNN", y_test, proba), {"KNN": threshold}, "Precision–recall curve (test films)"))
    left, right = st.columns(2)
    with left:
        show_chart(roc_curve_fig(y_test, proba, metrics["ROC AUC"], threshold, "KNN", "ROC curve (test films)"))
    with right:
        show_chart(proba_hist_fig(y_test, proba, threshold, bin_size=max(0.02, 1 / (k + 1)) if k <= 15 else 0.025))
    if k <= 15:
        st.caption(f"With K = {k}, a film's 'probability' is the share of its {k} neighbours that were released, "
                   f"so it can only take {k + 1} values.")

    # ---- tuning: K, distance metric and weighting -----------------------------------------
    st.subheader("Choosing K (5-fold CV on the training years)")
    eu = cv[(cv["metric"] == "euclidean") & (cv["weights"] == "uniform")].sort_values("k")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=eu["k"], y=1 - eu["train_balanced_accuracy"], mode="lines+markers",
                             name="Training folds", line=dict(color="#636EFA", width=3)))
    fig.add_trace(go.Scatter(x=eu["k"], y=1 - eu["cv_balanced_accuracy"], mode="lines+markers",
                             name="Held-out CV folds", line=dict(color="#EF553B", width=3)))
    fig.update_xaxes(title="Number of neighbors (K)")
    fig.update_yaxes(title="Mean balanced error", rangemode="tozero")
    show_chart(style(fig, "Changing K: standardized Euclidean distance, uniform votes", height=400))
    st.caption("Balanced error = 1 − balanced accuracy (lower is better). K = 1 fits the training folds perfectly "
               "but does worse on held-out folds (over-fitting); held-out error is lowest at K = 5 and creeps up as "
               "K grows and neighbourhoods are swamped by the majority class.")

    st.subheader("Euclidean vs. Manhattan, uniform vs. distance votes")
    fig = go.Figure()
    for (m, w), (color, dash) in LINE.items():
        sub = cv[(cv["metric"] == m) & (cv["weights"] == w)].sort_values("k")
        fig.add_trace(go.Scatter(x=sub["k"], y=1 - sub["cv_balanced_accuracy"], mode="lines+markers",
                                 name=f"{m.title()} · {w}", line=dict(color=color, dash=dash, width=3)))
    fig.add_trace(go.Scatter(x=[k], y=[1 - row["cv_balanced_accuracy"]], mode="markers", name="Current settings",
                             marker=dict(size=15, symbol="diamond", color="black")))
    fig.update_xaxes(title="K (number of neighbors, log scale)", type="log", tickvals=KNN_K_GRID)
    fig.update_yaxes(title="Mean CV balanced error")
    show_chart(style(fig, "Held-out CV balanced error for every setting tried", height=420))

    best_by_metric = cv.sort_values("cv_balanced_accuracy", ascending=False).groupby("metric").head(1)
    e = best_by_metric[best_by_metric["metric"] == "euclidean"].iloc[0]
    mh = best_by_metric[best_by_metric["metric"] == "manhattan"].iloc[0]
    left, right = st.columns([1, 1.2])
    with left:
        fig = go.Figure()
        for r_, color in [(e, "#3A6EA5"), (mh, "#E4572E")]:
            fig.add_trace(go.Bar(x=[r_["metric"].title()], y=[r_["cv_balanced_accuracy"]], marker_color=color,
                                 text=[f"{r_['cv_balanced_accuracy']:.1%}<br>K = {r_['k']}, {r_['weights']}"],
                                 textposition="outside", showlegend=False,
                                 error_y=dict(type="data", array=[r_["cv_std"]], visible=True)))
        lo = min(e["cv_balanced_accuracy"], mh["cv_balanced_accuracy"])
        fig.update_yaxes(range=[lo - 0.03, lo + 0.04], title="Best CV balanced accuracy", tickformat=".0%")
        show_chart(style(fig, "Euclidean vs. Manhattan (best setting of each)", height=360))
    with right:
        st.markdown(
            f"**Euclidean vs. Manhattan.** At their best settings the two metrics score "
            f"{e['cv_balanced_accuracy']:.1%} and {mh['cv_balanced_accuracy']:.1%}, a gap well inside the fold-to-fold "
            f"spread (± {e['cv_std'] * 100:.1f} pts), so the distance metric barely matters here. Both curves peak "
            "at small K and decline as K grows, because large neighbourhoods are dominated by the majority "
            "'not released' class. Euclidean was kept because it scored highest and is the standard choice for "
            "standardized features.")

    render_chosen(df, cv)


def render_chosen(df, cv):
    st.divider()
    st.subheader("✅ Chosen model (used in Model Comparison and the Predictor)")
    res = chosen_result(df)
    m = res["metrics"]
    best = cv.sort_values("cv_balanced_accuracy", ascending=False).iloc[0]
    k1 = cv[(cv["k"] == 1) & (cv["metric"] == "euclidean") & (cv["weights"] == "uniform")].iloc[0]
    k121 = cv[(cv["k"] == 121) & (cv["metric"] == "euclidean") & (cv["weights"] == "uniform")].iloc[0]
    dist5 = cv[(cv["k"] == 5) & (cv["metric"] == "euclidean") & (cv["weights"] == "distance")].iloc[0]
    man5 = cv[(cv["k"] == 5) & (cv["metric"] == "manhattan") & (cv["weights"] == "uniform")].iloc[0]
    a, b = st.columns([1.1, 1])
    with a:
        st.markdown(f"**{res['settings']}**  \nTrained on 2000–2018 premieres, tested once on "
                    f"**{len(res['y']):,} films** that premiered 2019–2024.")
        k = st.columns(3)
        k[0].metric("CV balanced accuracy", f"{best['cv_balanced_accuracy']:.1%}")
        k[1].metric("Test balanced accuracy", f"{m['Balanced accuracy']:.1%}")
        k[2].metric("Test accuracy", f"{m['Accuracy']:.1%}",
                    help=f"Always predicting 'not released' would score {1 - res['y'].mean():.1%}.")
        k = st.columns(3)
        k[0].metric("Test precision", f"{m['Precision']:.1%}")
        k[1].metric("Test recall", f"{m['Recall']:.1%}")
        k[2].metric("Majority baseline balanced acc.", "50.0%")
        cm = m["confusion_matrix"]
        k = st.columns(3)
        k[0].metric("Recall: no release", f"{cm[0, 0] / cm[0].sum():.1%}")
        k[1].metric("Recall: release", f"{cm[1, 1] / cm[1].sum():.1%}")
    with b:
        st.markdown("**Why each setting was picked**")
        rationale([
            ("Selection rule", "highest mean **balanced accuracy** in 5-fold cross-validation on the training "
             "years. Plain accuracy would reward predicting 'not released' for everything."),
            ("Standardized features", "on the raw scale runtime dominates every distance; standardizing lowered "
             "the CV balanced error in the notebook (a small gain at K = 5) and puts the 0/1 indicators on an equal "
             "footing with the counts."),
            ("K = 5", f"best CV score ({best['cv_balanced_accuracy']:.1%}). K = 1 memorises the training films "
             f"(training score {k1['train_balanced_accuracy']:.1%}, CV {k1['cv_balanced_accuracy']:.1%}), while "
             f"K = 121 over-smooths toward the majority class (CV {k121['cv_balanced_accuracy']:.1%})."),
            ("Euclidean", f"scored highest, though Manhattan at K = 5 ({man5['cv_balanced_accuracy']:.1%}) is within "
             "a point; see the comparison above."),
            ("Uniform votes", f"distance weighting did not help at K = 5 ({dist5['cv_balanced_accuracy']:.1%})."),
            ("Threshold 0.50", "a simple majority vote (3 of 5 neighbours), the notebook's default."),
        ])

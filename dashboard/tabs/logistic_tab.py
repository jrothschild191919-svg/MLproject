"""Tab: Logistic Regression, explored over the exact tuning grid of logistic_regression.ipynb."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.cached import get_lr_chosen_pipe, get_lr_grid, get_lr_index
from src.config import COLORS, MODEL_COLORS, NEGATIVE, POSITIVE, TARGET_BINARY
from src.modeling import (
    CHOSEN_LR, FEATURE_SET_LABELS, LR_MODELS, LR_SPLIT_TEXT, all_metrics, pretty_feature, ranking_metrics,
    split_summary, threshold_metrics, threshold_sweep,
)
from src.names import country_name
from src.plots import (
    confusion_matrix_fig, pr_curve_fig, proba_hist_fig, roc_curve_fig, style, threshold_sweep_fig,
)
from src.ui import metric_cards, rationale, show_chart, show_table, tradeoff_message

CARDS = ["Balanced accuracy", "Precision", "Recall", "F1", "ROC AUC", "PR AUC"]
KEYS = {"fs": "lr_fs", "model": "lr_model", "C": "lr_C"}


def _fmt_C(C):
    return "1e6" if C >= 1e6 else f"{C:g}"


def _readable(feature):
    if feature.startswith("Origin: "):
        return "Origin: " + country_name(feature[len("Origin: "):])
    return feature


def final_coefs():
    pipe = get_lr_chosen_pipe()
    raw = pipe[:-1].get_feature_names_out()
    return pd.DataFrame({"feature": [pretty_feature(n) for n in raw], "raw": raw,
                         "coefficient": pipe[-1].coef_.ravel()})


def festival_gain(grid, df, idx):
    """Slide 7's key finding: best film + festival vs. best film-only model on the test years. Per model type the
    C is chosen on validation, then the best of each feature set by test PR AUC (as in the notebook)."""
    yv, yt = df.loc[idx["val"], TARGET_BINARY], df.loc[idx["test"], TARGET_BINARY]
    best = {}
    for fs in FEATURE_SET_LABELS:
        rows = []
        for m in LR_MODELS:
            cands = [(k, r) for k, r in grid.items() if k[0] == fs and k[1] == m]
            k, r = max(cands, key=lambda kr: tuple(all_metrics(yv, kr[1]["val_proba"], kr[1]["threshold"])[x]
                                                   for x in ["PR AUC", "ROC AUC", "F1"]))
            rows.append(ranking_metrics(yt, r["test_proba"]))
        best[fs] = max(rows, key=lambda m_: m_["PR AUC"])
    return (best["film_plus_festival"]["PR AUC"] - best["film_only"]["PR AUC"],
            best["film_plus_festival"]["ROC AUC"] - best["film_only"]["ROC AUC"])


def grid_table(grid, y_val):
    rows = []
    for (fs, model, C), r in grid.items():
        m = all_metrics(y_val, r["val_proba"], r["threshold"])
        rows.append({"Feature set": FEATURE_SET_LABELS[fs], "Model": LR_MODELS[model][0], "C": _fmt_C(C),
                     "PR AUC": m["PR AUC"], "ROC AUC": m["ROC AUC"], "F1": m["F1"],
                     "Best-F1 threshold": r["threshold"], "Converged": "yes" if r["converged"] else "no",
                     "_key": (fs, model, C)})
    return pd.DataFrame(rows).sort_values(["PR AUC", "ROC AUC", "F1"], ascending=False).reset_index(drop=True)


def chosen_result(df):
    """The selected model, scored on the held-out test years (refit on train + validation)."""
    g = get_lr_grid()
    idx = get_lr_index(df)
    key = (CHOSEN_LR["feature_set"], CHOSEN_LR["model"], CHOSEN_LR["C"])
    r = g["grid"][key]
    y_test = df.loc[idx["test"], TARGET_BINARY]
    return {"name": "Logistic Regression", "threshold": r["threshold"], "proba": r["test_proba"],
            "index": idx["test"], "y": y_test, "metrics": all_metrics(y_test, r["test_proba"], r["threshold"]),
            "settings": f"Film + festival features, Lasso (L1), C = 1, threshold {r['threshold']:.2f}",
            "test_name": "first festival 2021–2024"}


def _load_chosen():
    st.session_state[KEYS["fs"]] = CHOSEN_LR["feature_set"]
    st.session_state[KEYS["model"]] = CHOSEN_LR["model"]
    st.session_state[KEYS["C"]] = CHOSEN_LR["C"]


def render(df):
    st.header("Logistic Regression")
    st.write("Predicts whether a festival film gets a **U.S. theatrical release within two years of its first "
             "festival**. Every setting below is one the team actually tried in the project notebook; scores "
             "are on the **validation years (2019–2020)** using a model trained on 2000–2018.")

    lr = get_lr_grid()
    grid = lr["grid"]
    idx = get_lr_index(df)
    y_val = df.loc[idx["val"], TARGET_BINARY]

    with st.expander("Data split and modelling notes"):
        show_table(split_summary(df, idx, LR_SPLIT_TEXT).style.format(
            {"Films": "{:,}", "Released within 2 yrs": "{:,}", "Release rate": "{:.1%}"}))
        st.markdown(
            "- **Chronological split by first-festival year**, so the model is always tested on films that came "
            "after the ones it learned from, exactly as it would be used in practice.\n"
            "- Sample: films whose first festival was 2000–2024 and whose U.S. date is not before that festival "
            f"({sum(len(v) for v in idx.values()):,} films).\n"
            "- Numbers (runtime, premiere year, # genres, # directors / writers / producers) are median-imputed "
            "and standardized; 0/1 indicators (genres, festivals, origin countries, documentary, U.S. production, "
            "English) are left as 0/1. Everything is fitted on training rows only.\n"
            "- Excluded as leakage: release dates, `vote_count`, and **`n_festivals`** (a film's lifetime festival "
            "count keeps growing after its first festival, so it is not known at prediction time).")

    # ---- controls -----------------------------------------------------------------
    for k, v in [("fs", CHOSEN_LR["feature_set"]), ("model", CHOSEN_LR["model"]), ("C", CHOSEN_LR["C"])]:
        st.session_state.setdefault(KEYS[k], v)
    c1, c2, c3, c4 = st.columns([1.3, 1.5, 1.1, 1.4])
    fs = c1.radio("Feature set", list(FEATURE_SET_LABELS), format_func=FEATURE_SET_LABELS.get, key=KEYS["fs"])
    model = c2.radio("Model", list(LR_MODELS), format_func=lambda m: LR_MODELS[m][0], key=KEYS["model"])
    Cs = LR_MODELS[model][1]
    if st.session_state[KEYS["C"]] not in Cs:
        st.session_state[KEYS["C"]] = 1.0 if 1.0 in Cs else Cs[0]
    C = c3.select_slider("C (smaller = stronger penalty)", options=Cs, key=KEYS["C"], format_func=_fmt_C,
                         disabled=len(Cs) == 1)
    r = grid[(fs, model, float(C))]
    with c4:
        threshold = st.slider("Decision threshold", 0.05, 0.95, float(round(r["threshold"], 2)), 0.01,
                              key=f"lr_thr_{fs}_{model}_{C}",
                              help="Starts at the threshold that maximises F1 on the validation years, as in "
                                   "the notebook. Moving it does not retrain the model.")
    proba = r["val_proba"]
    is_chosen_config = (fs, model, float(C)) == (CHOSEN_LR["feature_set"], CHOSEN_LR["model"], CHOSEN_LR["C"])
    metrics = all_metrics(y_val, proba, threshold)
    chosen = grid[(CHOSEN_LR["feature_set"], CHOSEN_LR["model"], CHOSEN_LR["C"])]
    baseline = all_metrics(y_val, chosen["val_proba"], chosen["threshold"])
    is_chosen = (fs, model, float(C)) == (CHOSEN_LR["feature_set"], CHOSEN_LR["model"], CHOSEN_LR["C"]) \
        and abs(threshold - chosen["threshold"]) < 0.005
    if is_chosen:
        st.success("These are the **chosen model's** settings (used in Model Comparison and the Predictor).")
    else:
        st.button("↺ Load the chosen model's settings", on_click=_load_chosen, key="lr_load_chosen")
    if not r["converged"]:
        st.warning("This configuration hit the iteration limit before converging (as in the notebook).")

    metric_cards(metrics, CARDS, None if is_chosen else baseline)
    st.info(tradeoff_message(metrics, threshold, "validation"))

    left, right = st.columns(2)
    with left:
        show_chart(confusion_matrix_fig(metrics["confusion_matrix"], "Confusion matrix (validation years)"))
    with right:
        show_chart(pr_curve_fig(("Logistic Regression", y_val, proba), {"Logistic Regression": threshold},
                                "Precision–recall curve (validation years)"))
    left, right = st.columns(2)
    with left:
        show_chart(roc_curve_fig(y_val, proba, metrics["ROC AUC"], threshold, "Logistic regression",
                                 "ROC curve (validation years)"))
    with right:
        show_chart(proba_hist_fig(y_val, proba, threshold))
    sweep = threshold_sweep(y_val, proba, np.round(np.arange(0.05, 0.951, 0.01), 2))
    show_chart(threshold_sweep_fig(sweep, threshold))

    # ---- tuning grid ------------------------------------------------------------------
    st.subheader("How the settings compare (validation years)")
    table = grid_table(grid, y_val)
    plot = table[table["Model"] != LR_MODELS["standard_logit"][0]].copy()
    plot["C value"] = plot["_key"].map(lambda k: k[2])
    plot["Series"] = plot["Model"] + " · " + plot["Feature set"].str.split(" \\(").str[0]
    fig = px.line(plot.sort_values("C value"), x="C value", y="PR AUC", color="Series", markers=True, log_x=True,
                  color_discrete_sequence=["#1B998B", "#3A6EA5", "#9BC9C2", "#A7B9D6"])
    for _, row in table[table["Model"] == LR_MODELS["standard_logit"][0]].iterrows():
        fig.add_hline(y=row["PR AUC"], line_dash="dot", line_color="grey",
                      annotation_text=f"standard · {row['Feature set'].split(' (')[0]}: {row['PR AUC']:.2f}",
                      annotation_position="bottom right")
    fig.add_trace(go.Scatter(x=[CHOSEN_LR["C"]], y=[table.loc[0, "PR AUC"]], mode="markers", name="Chosen",
                             marker=dict(size=16, symbol="star", color=COLORS[NEGATIVE])))
    fig.update_xaxes(title="C (log scale)", tickvals=[0.01, 0.1, 1, 3, 10, 30], hoverformat=".2f")
    show_chart(style(fig, "Validation PR AUC across the tuning grid", height=400))
    with st.expander("Full tuning table (sorted by validation PR AUC, the selection rule)"):
        show_table(table.drop(columns="_key").style.format(
            {"PR AUC": "{:.2f}", "ROC AUC": "{:.2f}", "F1": "{:.1%}", "Best-F1 threshold": "{:.2f}"}))

    # ---- coefficients -----------------------------------------------------------------
    st.subheader("What drives the predictions?")
    if is_chosen_config:
        coefs = final_coefs()
        st.caption("Chosen model: coefficients from the final fit on 2000–2020 (train + validation), the same fit "
                   "the slides' odds ratios come from.")
    else:
        coefs = r["coefs"].copy()
        st.caption("Coefficients from the fit on the training years (2000–2018).")
    coefs["feature"] = coefs["feature"].map(_readable)
    coefs["odds_ratio"] = np.exp(coefs["coefficient"])
    coefs = coefs.reindex(coefs["coefficient"].abs().sort_values(ascending=False).index)
    st.caption("Numeric features are standardized, so their coefficient is the change in log-odds per +1 standard "
               "deviation. A 0/1 indicator's coefficient is the effect of having it (e.g. premiering at that "
               "festival), holding the rest fixed. Associations, not causal effects.")
    if model == "lasso_logit":
        zeros = int((coefs["coefficient"] == 0).sum())
        st.success(f"Lasso set **{zeros} of {len(coefs)}** coefficients to exactly zero.")
    top_n = st.slider("Number of coefficients to show", 5, 40, 20, key="lr_topn")
    top = coefs[coefs["coefficient"] != 0].head(top_n).iloc[::-1].copy()
    top["Effect"] = np.where(top["coefficient"] > 0, "Raises the odds of release", "Lowers the odds of release")
    fig = px.bar(top, x="coefficient", y="feature", orientation="h", color="Effect",
                 color_discrete_map={"Raises the odds of release": COLORS[POSITIVE],
                                     "Lowers the odds of release": COLORS[NEGATIVE]},
                 hover_data={"odds_ratio": ":.2f", "coefficient": ":.2f", "feature": False, "Effect": False})
    fig.update_xaxes(title="Coefficient (log-odds)")
    fig.update_yaxes(title=None)
    show_chart(style(fig, f"Top {len(top)} coefficients by size", height=max(380, 24 * len(top) + 120)))
    with st.expander("All coefficients (with odds ratios)"):
        out = coefs[["feature", "coefficient", "odds_ratio"]].rename(
            columns={"feature": "Feature", "coefficient": "Coefficient", "odds_ratio": "Odds ratio"})
        show_table(out.style.format({"Coefficient": "{:.2f}", "Odds ratio": "{:.2f}"}))
        st.download_button("⬇️ Download coefficients (CSV)", out.to_csv(index=False),
                           file_name="logistic_coefficients.csv", mime="text/csv", key="lr_dl_coef")

    # ---- the chosen model -------------------------------------------------------------
    render_chosen(df, table, grid, y_val)


def render_chosen(df, table, grid, y_val):
    st.divider()
    st.subheader("✅ Chosen model (used in Model Comparison and the Predictor)")
    res = chosen_result(df)
    best = table.iloc[0]
    film_best = table[table["Feature set"] == FEATURE_SET_LABELS["film_only"]].iloc[0]
    ridge_same = table[(table["Feature set"] == FEATURE_SET_LABELS["film_plus_festival"])
                       & (table["Model"] == LR_MODELS["ridge_logit"][0])].iloc[0]
    std_same = table[(table["Feature set"] == FEATURE_SET_LABELS["film_plus_festival"])
                     & (table["Model"] == LR_MODELS["standard_logit"][0])].iloc[0]
    chosen = grid[(CHOSEN_LR["feature_set"], CHOSEN_LR["model"], CHOSEN_LR["C"])]
    nonzero = int((chosen["coefs"]["coefficient"] != 0).sum())
    c001 = table[(table["Feature set"] == FEATURE_SET_LABELS["film_plus_festival"])
                 & (table["Model"] == LR_MODELS["lasso_logit"][0]) & (table["C"] == "0.01")]["PR AUC"].iloc[0]
    val_rate = y_val.mean()

    a, b = st.columns([1.1, 1])
    with a:
        st.markdown(f"**{res['settings']}**  \nTrained on 2000–2020 first-festival years, tested once on "
                    f"**{len(res['y']):,} films** whose first festival was 2021–2024.")
        m = res["metrics"]
        k = st.columns(3)
        k[0].metric("Test ROC AUC", f"{m['ROC AUC']:.2f}")
        k[1].metric("Test PR AUC", f"{m['PR AUC']:.2f}")
        k[2].metric("Test F1", f"{m['F1']:.1%}")
        k = st.columns(3)
        k[0].metric("Test precision", f"{m['Precision']:.1%}")
        k[1].metric("Test recall", f"{m['Recall']:.1%}")
        k[2].metric("Majority baseline PR AUC", f"{res['y'].mean():.2f}",
                    help="A model that ignores the features scores PR AUC equal to the release rate.")
    with b:
        st.markdown("**Why each setting was picked**")
        rationale([
            ("Selection rule", "highest validation **PR AUC** (then ROC AUC, then F1). Releases are only "
             f"{val_rate:.0%} of validation films, and PR AUC rewards finding them without drowning in false "
             "alarms. The test years were never used to choose."),
            ("Film + festival features", f"festival indicators raised validation PR AUC from "
             f"{film_best['PR AUC']:.2f} (best film-only model) to {best['PR AUC']:.2f}; where a film premieres "
             "carries real information about its U.S. prospects."),
            ("Lasso (L1)", f"Lasso, Ridge ({ridge_same['PR AUC']:.2f}) and the unpenalized model "
             f"({std_same['PR AUC']:.2f}) are essentially tied on accuracy; Lasso scored highest and keeps only "
             f"{nonzero} of {len(chosen['coefs'])} coefficients, so it is the simplest model to explain."),
            ("C = 1", "the top score on the grid. Any C from 0.1 upward performs about the same; only the strongest "
             f"penalty (C = 0.01, PR AUC {c001:.2f}) clearly hurts, because it shrinks away real festival and genre "
             "effects."),
            (f"Threshold {res['threshold']:.2f}", "maximises F1 on the validation years. It sits below 0.50 "
             "because releases are the minority class; at 0.50 the model would miss many of them."),
            ("No class weights", "probabilities stay on the real-world scale (see calibration in Model "
             "Comparison); the imbalance is handled by the threshold instead."),
        ])

    d_pr, d_roc = festival_gain(grid, df, get_lr_index(df))
    st.success(f"**Key finding:** adding festival features improved test PR-AUC by **{d_pr:.2f}** "
               f"({d_pr:.3f}) and ROC-AUC by **{d_roc:.2f}** ({d_roc:.3f}), best film + festival model vs. best "
               "film-only model.")
    coefs = final_coefs()
    fest = coefs[coefs["raw"].str.contains("__fest_")].copy()
    fest["odds"] = np.exp(fest["coefficient"])
    fest["name"] = fest["feature"].str.replace("Festival: ", "", regex=False)
    top = fest.sort_values("odds", ascending=False).head(10).iloc[::-1]
    fig = go.Figure(go.Bar(x=top["odds"], y=top["name"], orientation="h", marker_color="#F2A541",
                           text=[f"{v:.2f}×" for v in top["odds"]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: odds × %{x:.2f}<extra></extra>"))
    fig.add_vline(x=1, line_dash="dot", line_color="grey")
    fig.update_xaxes(title="Estimated odds ratio (not a causal effect)", range=[0, top["odds"].max() * 1.15])
    fig.update_yaxes(title=None)
    show_chart(style(fig, "Top festival associations (odds ratio for premiering there)", height=430))
    st.caption("Holding other features fixed, premiering at Telluride is associated with about 11.5× the odds of a "
               "U.S. theatrical release within two years, Cannes about 6.9× and Sundance about 5.1×.")

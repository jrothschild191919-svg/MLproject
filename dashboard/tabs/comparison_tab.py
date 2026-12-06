"""Tab: Model comparison of the two CHOSEN models (as presented in the slides)."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import MODEL_COLORS
from src.modeling import LOWER_IS_BETTER, all_metrics
from src.plots import calibration_fig, pr_curve_fig, roc_multi_fig, style
from src.ui import PERCENT_METRICS, fmt_metric, show_chart, show_table

TIE = 0.005
SHOWN = ["Accuracy", "Balanced accuracy", "Precision", "Recall", "F1", "ROC AUC", "PR AUC"]


def _table(a, b):
    rows = []
    for name in SHOWN:
        x, y = a["metrics"][name], b["metrics"][name]
        winner = "Tie" if abs(x - y) < TIE else (a["name"] if (x > y) != (name in LOWER_IS_BETTER) else b["name"])
        rows.append({"Metric": name, a["name"]: x, b["name"]: y, "Difference (KNN − LR)": y - x,
                     "Stronger": winner})
    return pd.DataFrame(rows)


def _fmt_rows(df, value_cols, diff_col=None):
    """Format each row by its metric: percentages for threshold-based scores, decimals for AUCs."""
    out = df.copy()
    for col in value_cols:
        out[col] = [fmt_metric(m, v) for m, v in zip(df["Metric"], df[col])]
    if diff_col:
        out[diff_col] = [f"{v * 100:+.1f} pts" if m in PERCENT_METRICS else f"{v:+.2f}"
                         for m, v in zip(df["Metric"], df[diff_col])]
    return out


def render(lr, knn):
    st.header("Model comparison")
    st.write("Both **chosen** models, exactly as selected in the project notebooks. Their own tabs explain each "
             "setting; changing the sliders there does not change this page.")
    c1, c2 = st.columns(2)
    c1.markdown(f"**{lr['name']}**  \n{lr['settings']}")
    c2.markdown(f"**{knn['name']}**  \n{knn['settings']}")

    # ---- as reported -------------------------------------------------------------------
    st.subheader("1 · Each model on its own held-out test set (as in the slides)")
    own = pd.DataFrame({
        "Metric": SHOWN,
        f"{lr['name']} (test: {lr['test_name']}, {len(lr['y']):,} films)": [lr["metrics"][m] for m in SHOWN],
        f"{knn['name']} (test: {knn['test_name']}, {len(knn['y']):,} films)": [knn["metrics"][m] for m in SHOWN],
    })
    show_table(_fmt_rows(own, [c for c in own.columns if c != "Metric"]))
    st.caption("The two notebooks used different test sets (LR splits on first-festival year, KNN on premiere "
               "year), so this table is not a like-for-like contest. Section 2 fixes that.")

    # ---- head to head -------------------------------------------------------------------
    common = lr["index"].intersection(knn["index"])
    lr_s = pd.Series(lr["proba"], index=lr["index"]).loc[common]
    knn_s = pd.Series(knn["proba"], index=knn["index"]).loc[common]
    y = lr["y"].loc[common]
    a = {**lr, "proba": lr_s.to_numpy(), "metrics": all_metrics(y, lr_s.to_numpy(), lr["threshold"])}
    b = {**knn, "proba": knn_s.to_numpy(), "metrics": all_metrics(y, knn_s.to_numpy(), knn["threshold"])}

    st.subheader("2 · Head to head on the same films")
    st.write(f"The **{len(common):,} films** that are in *both* test sets (first festival 2021–2024 and premiere "
             "2019–2024). Neither model saw any of them during training or tuning.")
    table = _table(a, b)
    show_table(_fmt_rows(table, [a["name"], b["name"]], diff_col="Difference (KNN − LR)"))
    wins = table["Stronger"].value_counts()
    st.markdown(f"**Leads on:** {a['name']}: {wins.get(a['name'], 0)} metrics · {b['name']}: "
                f"{wins.get(b['name'], 0)} metrics · ties: {wins.get('Tie', 0)}")

    fig = go.Figure()
    for model in [a, b]:
        fig.add_trace(go.Bar(x=SHOWN, y=[model["metrics"][m] for m in SHOWN], name=model["name"],
                             marker_color=MODEL_COLORS[model["name"]],
                             text=[fmt_metric(m, model["metrics"][m]) for m in SHOWN], textposition="outside"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.1], title="Score")
    show_chart(style(fig, "Higher-is-better metrics", height=420, title_size=22))

    st.subheader("3 · Curves side by side (same films)")
    models = [(a["name"], y, a["proba"]), (b["name"], y, b["proba"])]
    l, r = st.columns(2)
    with l:
        show_chart(roc_multi_fig(models, "ROC curves"))
    with r:
        show_chart(pr_curve_fig(models, {a["name"]: a["threshold"], b["name"]: b["threshold"]},
                                "Precision–recall curves"))
    show_chart(calibration_fig(models))
    st.caption("Logistic regression gives a smooth ranking of every film, which is why its ROC and PR curves "
               "dominate. With K = 5, KNN can only output 0, 0.2, 0.4, 0.6, 0.8 or 1, so its curves have just a "
               "few corners and its probabilities are coarse. Calibration: points on the dashed line mean a "
               "predicted 30% really comes true about 30% of the time.")
    pa, pb = a["metrics"]["PR AUC"], b["metrics"]["PR AUC"]
    ba, bb = a["metrics"]["Balanced accuracy"], b["metrics"]["Balanced accuracy"]
    better = a["name"] if pa > pb else b["name"]
    st.info(f"**Bottom line.** On the same unseen films, {better} ranks releases better (PR AUC {pa:.2f} for "
            f"logistic regression vs. {pb:.2f} for KNN); at their chosen thresholds balanced accuracy is "
            f"{ba:.1%} vs. {bb:.1%}. Logistic regression is also easier to explain through its coefficients, "
            "while KNN explains a prediction by pointing at similar real films (see the Predictor).")

    pred = pd.DataFrame({"tmdb_id": lr["df"].loc[common, "tmdb_id"], "title": lr["df"].loc[common, "title"],
                         "actual": y.to_numpy(), "p_release_logistic": a["proba"], "p_release_knn": b["proba"]})
    st.download_button("⬇️ Download head-to-head predictions (CSV)", pred.to_csv(index=False),
                       file_name="predictions_head_to_head.csv", mime="text/csv", key="cmp_dl_pred")

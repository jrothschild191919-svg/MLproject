"""Tab 3: K-Nearest Neighbors."""
import plotly.graph_objects as go
import streamlit as st

from src.cached import knn_sweep, train_knn
from src.config import COLORS, NEGATIVE, POSITIVE
from src.modeling import KNN_K_GRID, METRIC_NAMES, all_metrics
from src.plots import confusion_matrix_fig, roc_curve_fig, style
from src.ui import metric_cards, show_chart, tradeoff_message
from tabs import comparison_tab


def render(splits, lr_result):
    st.header("K-Nearest Neighbors")
    st.write(f"Predicts **{POSITIVE}** vs. **{NEGATIVE}** by looking at the K most similar training "
             "films and letting them vote. It uses the same predictors and the same "
             "train/validation split as Logistic Regression.")

    prevalence = float(splits["y_train"].mean())
    with st.expander("Notes on preprocessing and class imbalance"):
        st.markdown(
            "- Numbers: median imputation + standardization. Categories: most-frequent "
            "imputation + one-hot encoding. All **fitted on training data only**.\n"
            f"- KNN has no class-weight option, and only {prevalence:.1%} of training films are "
            "released, so neighbour votes lean toward *Not Released*. We therefore (1) judge it "
            "with balanced accuracy, F1 and ROC AUC rather than plain accuracy and (2) default the "
            f"decision threshold to the training release rate ({prevalence:.2f}) instead of 0.50.\n"
            "- With K = 1 the 'probability' is only ever 0 or 1, so log loss is very large; "
            "bigger K gives smoother, better-calibrated probabilities.")

    c1, c2, c3, c4 = st.columns([1.4, 1, 1, 1.4])
    k = c1.slider("Number of neighbors (K)", 1, 101, 15, key="knn_k")
    metric = c2.radio("Distance metric", ["euclidean", "manhattan"], key="knn_metric")
    weights = c3.radio("Weighting", ["uniform", "distance"], key="knn_weights",
                       help="'distance' lets closer neighbours count more.")
    threshold = c4.slider("Decision threshold", 0.05, 0.95, round(prevalence, 2), 0.01,
                          key="knn_threshold")

    proba = train_knn(splits, k, metric, weights)        # cached
    y_val = splits["y_val"]
    metrics = all_metrics(y_val, proba, threshold)
    baseline = all_metrics(y_val, proba, round(prevalence, 2))
    metric_cards(metrics, baseline)
    st.info(tradeoff_message(metrics, threshold))

    left, right = st.columns(2)
    with left:
        show_chart(confusion_matrix_fig(metrics["confusion_matrix"]))
    with right:
        show_chart(roc_curve_fig(y_val, proba, metrics["ROC AUC"], threshold, "KNN"))

    # ---- performance across K ---------------------------------------------
    st.subheader("Performance across K")
    sweep = knn_sweep(splits, metric, weights)           # cached
    metric_to_plot = st.radio("Metric", METRIC_NAMES, index=0, horizontal=True, key="knn_sweep_metric")
    show_lr = st.checkbox("Show Logistic Regression's score as a reference line", value=True,
                          key="knn_show_lr")
    values = [all_metrics(y_val, sweep[kk], threshold)[metric_to_plot] for kk in KNN_K_GRID]
    fig = go.Figure(go.Scatter(x=KNN_K_GRID, y=values, mode="lines+markers", name="KNN",
                               line=dict(color="#3A6EA5", width=3)))
    fig.add_trace(go.Scatter(x=[k], y=[metrics[metric_to_plot]], mode="markers",
                             name=f"Selected K = {k}",
                             marker=dict(size=14, symbol="diamond", color=COLORS[NEGATIVE])))
    if show_lr:
        fig.add_hline(y=lr_result["metrics"][metric_to_plot], line_dash="dash",
                      line_color=COLORS[POSITIVE], annotation_text="Logistic Regression")
    fig.update_xaxes(title="K (number of neighbors)", type="log", tickvals=KNN_K_GRID)
    fig.update_yaxes(title=metric_to_plot)
    show_chart(style(fig, f"Validation {metric_to_plot} vs. K "
                          f"({metric}, {weights}, threshold {threshold:.2f})", height=400))
    st.caption("This curve uses the current distance metric, weighting and threshold. For speed it "
               "reads every K from one neighbour search, so on rare ties between equally distant "
               "films (~1% of rows) it can differ very slightly from the selected-K marker.")

    result = {"name": "KNN", "settings": f"K={k}, {metric}, {weights}, threshold {threshold:.2f}",
              "metrics": metrics, "proba": proba, "threshold": threshold}
    with st.expander("Compare with Logistic Regression"):
        comparison_tab.render(lr_result, result, show_header=False)
    return result

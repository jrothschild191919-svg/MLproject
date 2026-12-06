"""Model comparison table + chart (used in its own tab and inside the KNN tab)."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import COLORS
from src.modeling import LOWER_IS_BETTER, METRIC_NAMES
from src.plots import style
from src.ui import show_chart, show_table

TIE_TOLERANCE = 0.0005  # differences smaller than this are reported as a tie


def comparison_table(lr, knn) -> pd.DataFrame:
    rows = []
    for name in METRIC_NAMES:
        a, b = lr["metrics"][name], knn["metrics"][name]
        if abs(a - b) < TIE_TOLERANCE:
            winner = "Tie"
        elif (a < b) == (name in LOWER_IS_BETTER):
            winner = lr["name"]
        else:
            winner = knn["name"]
        rows.append({"Metric": name + (" (lower is better)" if name in LOWER_IS_BETTER else ""),
                     lr["name"]: a, knn["name"]: b,
                     "Difference (KNN − LR)": b - a, "Stronger model": winner})
    return pd.DataFrame(rows)


def render(lr, knn, show_header=True):
    if show_header:
        st.header("Model comparison")
    st.write(f"Both models are scored on the **same {len(lr['proba']):,} validation films**, "
             "using the settings currently chosen in their tabs.")
    c1, c2 = st.columns(2)
    c1.markdown(f"**{lr['name']}**  \n{lr['settings']}")
    c2.markdown(f"**{knn['name']}**  \n{knn['settings']}")

    table = comparison_table(lr, knn)
    show_table(table.style.format({lr["name"]: "{:.3f}", knn["name"]: "{:.3f}",
                                   "Difference (KNN − LR)": "{:+.3f}"}))

    wins = table["Stronger model"].value_counts()
    st.markdown(f"**Leads on:** {lr['name']} — {wins.get(lr['name'], 0)} metrics · "
                f"{knn['name']} — {wins.get(knn['name'], 0)} metrics · "
                f"ties — {wins.get('Tie', 0)}")
    st.caption("No model is declared best overall: the right choice depends on the goal. "
               "Precision, recall, F1 and balanced accuracy depend on each model's decision "
               "threshold; ROC AUC and log loss do not.")

    left, right = st.columns([3, 1])
    higher = [m for m in METRIC_NAMES if m not in LOWER_IS_BETTER]
    fig = go.Figure()
    for model, color in [(lr, COLORS["Released"]), (knn, "#3A6EA5")]:
        fig.add_trace(go.Bar(x=higher, y=[model["metrics"][m] for m in higher], name=model["name"],
                             marker_color=color, text=[f"{model['metrics'][m]:.3f}" for m in higher],
                             textposition="outside"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.05], title="Score (higher is better)")
    with left:
        show_chart(style(fig, "Higher-is-better metrics", height=380))
    fig2 = go.Figure()
    for model, color in [(lr, COLORS["Released"]), (knn, "#3A6EA5")]:
        fig2.add_trace(go.Bar(x=[model["name"]], y=[model["metrics"]["Log loss"]],
                              marker_color=color, showlegend=False,
                              text=[f"{model['metrics']['Log loss']:.3f}"], textposition="outside"))
    fig2.update_yaxes(title="Log loss (lower is better)", rangemode="tozero")
    with right:
        show_chart(style(fig2, "Log loss", height=380))

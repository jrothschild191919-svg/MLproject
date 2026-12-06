"""Reusable Plotly figures for the model tabs (no Streamlit code)."""
import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import roc_curve

from .config import COLORS, NEGATIVE, PLOTLY_TEMPLATE, POSITIVE


def style(fig, title=None, height=380):
    """Apply one consistent look to every figure."""
    fig.update_layout(
        template=PLOTLY_TEMPLATE, height=height,
        title=dict(text=title, x=0, font=dict(size=16)) if title else None,
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        font=dict(size=13),
    )
    return fig


def confusion_matrix_fig(cm, title="Confusion matrix (validation set)"):
    """Cells show counts; colour shows the share of each ACTUAL class, so the
    smaller 'Released' class is not visually drowned out."""
    cm = np.asarray(cm)
    labels = [NEGATIVE, POSITIVE]
    share = cm / cm.sum(axis=1, keepdims=True)
    text = [[f"<b>{cm[i, j]:,}</b><br>{share[i, j]:.1%} of actual<br>{labels[i]}"
             for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=share, x=[f"Predicted: {l}" for l in labels], y=[f"Actual: {l}" for l in labels],
        text=text, texttemplate="%{text}", colorscale="Teal", zmin=0, zmax=1,
        showscale=False, hoverinfo="skip"))
    fig.update_yaxes(autorange="reversed")
    return style(fig, title, height=360)


def roc_curve_fig(y_true, proba, auc, threshold=None, name="Model"):
    fpr, tpr, _ = roc_curve(y_true, proba)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC = {auc:.3f})",
                             line=dict(color=COLORS[POSITIVE], width=3)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guessing",
                             line=dict(color="grey", dash="dash")))
    if threshold is not None:
        pred = np.asarray(proba) >= threshold
        y = np.asarray(y_true) == 1
        fig.add_trace(go.Scatter(
            x=[(pred & ~y).sum() / max((~y).sum(), 1)], y=[(pred & y).sum() / max(y.sum(), 1)],
            mode="markers", name=f"Current threshold ({threshold:.2f})",
            marker=dict(size=14, symbol="diamond", color=COLORS[NEGATIVE],
                        line=dict(width=1, color="white"))))
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate (recall)", range=[0, 1.02])
    return style(fig, "ROC curve (validation set)", height=360)


def threshold_sweep_fig(sweep_df, current_threshold):
    fig = go.Figure()
    for metric in ["Recall", "Precision", "F1", "Balanced accuracy"]:
        fig.add_trace(go.Scatter(x=sweep_df["Threshold"], y=sweep_df[metric],
                                 mode="lines", name=metric))
    fig.add_vline(x=current_threshold, line_dash="dash", line_color="grey",
                  annotation_text=f"threshold {current_threshold:.2f}")
    fig.update_xaxes(title="Decision threshold")
    fig.update_yaxes(title="Score", tickformat=".0%", range=[0, 1])
    return style(fig, "How the metrics move as the threshold changes", height=380)

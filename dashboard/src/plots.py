"""Reusable Plotly figures for the model tabs (no Streamlit code)."""
import numpy as np
import plotly.graph_objects as go
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from .config import COLORS, MODEL_COLORS, NEGATIVE, PLOTLY_TEMPLATE, POSITIVE


def style(fig, title=None, height=380, title_size=17):
    """Apply one consistent look to every figure.

    The title sits at the very top with its own band of space and the legend sits
    between the title and the plot, so neither covers the other. Numeric hover values
    are rounded to two decimals (percent axes keep their % format)."""
    fig.update_layout(
        template=PLOTLY_TEMPLATE, height=height + (40 if title else 0),
        title=dict(text=title, x=0, xanchor="left", y=0.985, yanchor="top",
                   font=dict(size=title_size)) if title else None,
        margin=dict(l=10, r=20, t=100 if title else 40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0, title_text=""),
        font=dict(size=13),
    )

    def _round(axis):
        fmt = axis.tickformat or ""
        if "%" not in fmt and axis.type not in ("category", "date"):
            axis.update(hoverformat=".2f")
    fig.for_each_xaxis(_round)
    fig.for_each_yaxis(_round)
    return fig


def threshold_line(fig, x, label=None):
    """Dashed vertical line with its label placed to the RIGHT of the line."""
    fig.add_vline(x=x, line_dash="dash", line_color="#333333")
    fig.add_annotation(x=x, y=1, yref="paper", xanchor="left", yanchor="bottom", showarrow=False,
                       text=label or f"threshold {x:.2f}", xshift=4, font=dict(size=12))
    return fig


def confusion_matrix_fig(cm, title="Confusion matrix"):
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


def roc_curve_fig(y_true, proba, auc, threshold=None, name="Model", title="ROC curve"):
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
            hovertemplate="FPR %{x:.2f}<br>TPR %{y:.2f}<extra></extra>",
            mode="markers", name=f"Current threshold ({threshold:.2f})",
            marker=dict(size=14, symbol="diamond", color=COLORS[NEGATIVE],
                        line=dict(width=1, color="white"))))
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate (recall)", range=[0, 1.02])
    return style(fig, title, height=360)


def threshold_sweep_fig(sweep_df, current_threshold):
    fig = go.Figure()
    for metric in ["Recall", "Precision", "F1", "Balanced accuracy"]:
        fig.add_trace(go.Scatter(x=sweep_df["Threshold"], y=sweep_df[metric],
                                 mode="lines", name=metric))
    threshold_line(fig, current_threshold)
    fig.update_xaxes(title="Decision threshold")
    fig.update_yaxes(title="Score", tickformat=".0%", hoverformat=".1%", range=[0, 1])
    return style(fig, "How the metrics move as the threshold changes", height=400)


# ----------------------------------------------------------------------------
# Extra evaluation figures (accept one or several models)
# ----------------------------------------------------------------------------
def _models(models):
    """Accept a single (name, y_true, proba) tuple or a list of them."""
    return [models] if isinstance(models, tuple) else list(models)


def roc_multi_fig(models, title="ROC curves"):
    fig = go.Figure()
    for name, y_true, proba in _models(models):
        fpr, tpr, _ = roc_curve(y_true, proba)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(width=3, color=MODEL_COLORS.get(name)),
                                 name=f"{name} (AUC {roc_auc_score(y_true, proba):.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guessing",
                             line=dict(color="grey", dash="dash")))
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate (recall)", range=[0, 1.02])
    return style(fig, title, height=380)


def pr_curve_fig(models, threshold_points=None, title="Precision–recall curve"):
    """Precision vs. recall. Better than ROC for judging the smaller class.
    `threshold_points`: optional {name: threshold} to mark the current setting."""
    fig = go.Figure()
    base = None
    for name, y_true, proba in _models(models):
        prec, rec, thr = precision_recall_curve(y_true, proba)
        ap = average_precision_score(y_true, proba)
        base = float(np.mean(y_true))
        fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"{name} (AP {ap:.3f})",
                                 line=dict(width=3, color=MODEL_COLORS.get(name))))
        if threshold_points and name in threshold_points:
            t = threshold_points[name]
            pred = np.asarray(proba) >= t
            y = np.asarray(y_true) == 1
            r = (pred & y).sum() / max(y.sum(), 1)
            p = (pred & y).sum() / max(pred.sum(), 1)
            fig.add_trace(go.Scatter(x=[r], y=[p], mode="markers", showlegend=False,
                                     name=f"{name} @ {t:.2f}", hovertemplate=f"{name}: threshold {t:.2f}<br>"
                                     "recall %{x:.2f}<br>precision %{y:.2f}<extra></extra>",
                                     marker=dict(size=13, symbol="diamond", color=COLORS[NEGATIVE],
                                                 line=dict(width=1, color="white"))))
    if base is not None:
        fig.add_hline(y=base, line_dash="dash", line_color="grey",
                      annotation_text=f"random guessing ({base:.2f})", annotation_position="bottom left")
    fig.update_xaxes(title="Recall", range=[0, 1])
    fig.update_yaxes(title="Precision", range=[0, 1.02])
    return style(fig, title, height=380)


def calibration_fig(models, n_bins=10, title="Calibration: do predicted probabilities match reality?"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfectly calibrated",
                             line=dict(color="grey", dash="dash")))
    for name, y_true, proba in _models(models):
        frac, mean_pred = calibration_curve(y_true, proba, n_bins=n_bins, strategy="uniform")
        fig.add_trace(go.Scatter(x=mean_pred, y=frac, mode="lines+markers", name=name,
                                 line=dict(width=3, color=MODEL_COLORS.get(name))))
    fig.update_xaxes(title="Average predicted probability", range=[0, 1])
    fig.update_yaxes(title="Share actually released", range=[0, 1])
    return style(fig, title, height=380)


def proba_hist_fig(y_true, proba, threshold=None, title="How confident is the model?", bin_size=0.025):
    """Predicted-probability distribution for each actual class."""
    y = np.asarray(y_true)
    fig = go.Figure()
    for value, label in [(0, NEGATIVE), (1, POSITIVE)]:
        fig.add_trace(go.Histogram(x=np.asarray(proba)[y == value], name=f"Actually {label}",
                                   marker_color=COLORS[label], opacity=0.65,
                                   xbins=dict(start=0, end=1 + bin_size, size=bin_size), histnorm="percent",
                                   hovertemplate="P(release) %{x}<br>%{y:.2f}% of films<extra></extra>"))
    fig.update_layout(barmode="overlay")
    if threshold is not None:
        threshold_line(fig, threshold)
    fig.update_xaxes(title="Predicted probability of release", range=[0, 1])
    fig.update_yaxes(title="% of films in that class")
    return style(fig, title, height=380)


def gauge_fig(probability, title, reference=None, threshold=None):
    """A compact gauge for a single predicted probability."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number" + ("+delta" if reference is not None else ""),
        value=probability * 100,
        number=dict(suffix="%", valueformat=".2f"),
        delta=dict(reference=reference * 100, valueformat=".2f", suffix=" pts vs. avg film")
        if reference is not None else None,
        gauge=dict(axis=dict(range=[0, 100], ticksuffix="%"),
                   bar=dict(color=COLORS[POSITIVE] if probability >= (threshold or 0.5) else COLORS[NEGATIVE]),
                   steps=[dict(range=[0, 100], color="#F1F3F5")],
                   threshold=dict(line=dict(color="black", width=3), value=threshold * 100)
                   if threshold is not None else None),
        title=dict(text=title, font=dict(size=15))))
    fig.update_layout(template=PLOTLY_TEMPLATE, height=260, margin=dict(l=25, r=25, t=70, b=10))
    return fig

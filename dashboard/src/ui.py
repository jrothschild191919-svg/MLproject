"""Small Streamlit helpers shared by all tabs."""
import inspect

import streamlit as st

from .config import POSITIVE

_chart_counter = {"n": 0}
_PLOTLY_HAS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters
_DATAFRAME_HAS_WIDTH = "width" in inspect.signature(st.dataframe).parameters


def reset_chart_counter():
    """Call once at the top of every script run so chart keys stay stable."""
    _chart_counter["n"] = 0


def show_chart(fig):
    """Display a Plotly figure full-width (works on old and new Streamlit)."""
    _chart_counter["n"] += 1
    key = f"chart_{_chart_counter['n']}"
    if _PLOTLY_HAS_WIDTH:
        st.plotly_chart(fig, width="stretch", key=key)
    else:
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_table(df, **kwargs):
    if _DATAFRAME_HAS_WIDTH:
        st.dataframe(df, width="stretch", hide_index=True, **kwargs)
    else:
        st.dataframe(df, use_container_width=True, hide_index=True, **kwargs)


def pct(x, digits=1):
    return f"{x:.{digits}%}"


def metric_cards(metrics, baseline=None):
    """Six metric cards. If `baseline` (metrics at the default threshold) is
    given, threshold-dependent cards show the change versus that baseline."""
    cols = st.columns(6)
    fixed = [("Log loss", "{:.3f}"), ("ROC AUC", "{:.3f}")]
    moving = [("Balanced accuracy", "{:.1%}"), ("Precision", "{:.1%}"),
              ("Recall", "{:.1%}"), ("F1", "{:.1%}")]
    cols[0].metric("Log loss", fixed[0][1].format(metrics["Log loss"]),
                   help="Lower is better. Uses the predicted probabilities, "
                        "so it does NOT change with the threshold.")
    cols[1].metric("ROC AUC", fixed[1][1].format(metrics["ROC AUC"]),
                   help="Ability to rank released films above unreleased ones. "
                        "Does NOT change with the threshold.")
    for col, (name, fmt) in zip(cols[2:], moving):
        delta = None
        if baseline is not None and abs(metrics[name] - baseline[name]) >= 0.0005:
            delta = f"{(metrics[name] - baseline[name]) * 100:+.1f} pts vs default"
        col.metric(name, fmt.format(metrics[name]), delta=delta)


def tradeoff_message(metrics, threshold):
    """Plain-English summary of what the current threshold is doing."""
    tn, fp, fn, tp = metrics["confusion_matrix"].ravel()
    flagged = tp + fp
    return (
        f"At a threshold of **{threshold:.2f}**, the model flags **{flagged:,}** validation films "
        f"as likely **{POSITIVE}**. It finds **{tp:,} of {tp + fn:,}** films that really were released "
        f"(recall {metrics['Recall']:.1%}), but **{fp:,}** flagged films were *not* released "
        f"(precision {metrics['Precision']:.1%}).\n\n"
        "**The trade-off:** a *lower* threshold flags more films, so you catch more real releases "
        "(higher recall) but also raise more false alarms (lower precision). A *higher* threshold "
        "flags fewer, more confident films (higher precision) but misses more real releases."
    )

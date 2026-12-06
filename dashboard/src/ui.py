"""Small Streamlit helpers shared by all tabs."""
import inspect

import streamlit as st

from .config import POSITIVE

_chart_counter = {"n": 0}
_PLOTLY_HAS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters
_DATAFRAME_HAS_WIDTH = "width" in inspect.signature(st.dataframe).parameters

TEAM = ["Jaden Rothschild", "Jonathan Sutkus", "Rowan Rosenblum", "Aryan Thodupunuri", "Cameron Barlow"]


def reset_chart_counter():
    """Call once at the top of every script run so chart keys stay stable."""
    _chart_counter["n"] = 0


def show_chart(fig):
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


HELP = {
    "Balanced accuracy": "Average of the recall on each class, so the larger 'not released' class "
                         "cannot dominate. 0.50 = guessing.",
    "Precision": "Of the films predicted to be released, the share that really were.",
    "Recall": "Of the films that really were released, the share the model found.",
    "F1": "Harmonic mean of precision and recall.",
    "ROC AUC": "Chance that a random released film is scored above a random unreleased one. "
               "Does NOT depend on the threshold.",
    "PR AUC": "Average precision across all recall levels; the project's main selection metric "
              "because releases are the minority class. Does NOT depend on the threshold.",
    "Accuracy": "Share of all films classified correctly (misleading when classes are imbalanced).",
}


PERCENT_METRICS = {"Accuracy", "Balanced accuracy", "Precision", "Recall", "F1"}


def fmt_metric(name, value):
    """Threshold-based scores as percentages (as on the slides); ROC/PR AUC and log loss as decimals."""
    return f"{value:.1%}" if name in PERCENT_METRICS else f"{value:.2f}"


def metric_cards(metrics, names, baseline=None):
    """One card per metric. If `baseline` is given, threshold-dependent cards show
    the change versus it (in points)."""
    cols = st.columns(len(names))
    for col, name in zip(cols, names):
        delta = None
        if baseline is not None and name in baseline and abs(metrics[name] - baseline[name]) >= 0.0005:
            diff = metrics[name] - baseline[name]
            delta = (f"{diff * 100:+.1f} pts" if name in PERCENT_METRICS else f"{diff:+.2f}") + " vs. chosen"
        col.metric(name, fmt_metric(name, metrics[name]), delta=delta, help=HELP.get(name))


def tradeoff_message(metrics, threshold, set_name):
    tn, fp, fn, tp = metrics["confusion_matrix"].ravel()
    return (
        f"At a threshold of **{threshold:.2f}**, the model flags **{tp + fp:,}** {set_name} films as likely "
        f"**{POSITIVE}**. It finds **{tp:,} of {tp + fn:,}** films that really were released within two "
        f"years (recall {metrics['Recall']:.1%}), and **{fp:,}** flagged films were not "
        f"(precision {metrics['Precision']:.1%}).\n\n"
        "**The trade-off:** a lower threshold flags more films, catching more real releases (higher recall) "
        "but raising more false alarms (lower precision). A higher threshold does the opposite."
    )


def rationale(items):
    """A bordered box of 'why this setting' bullets: list of (setting, reason)."""
    with st.container(border=True):
        for setting, reason in items:
            st.markdown(f"**{setting}:** {reason}")


def inject_css():
    st.markdown("""
    <style>
      div[data-testid="stMetric"] {
          background: #F3F6F8; border-radius: 10px; padding: 10px 14px;
          border: 1px solid #E3E8EC;
      }
      div[data-testid="stMetricLabel"] p { font-size: 0.85rem; color: #52606D; }
      button[data-baseweb="tab"] p { font-size: 1rem; font-weight: 600; }
      .block-container { padding-top: 2rem; }
    </style>""", unsafe_allow_html=True)

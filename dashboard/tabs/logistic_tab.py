"""Tab 2: Logistic Regression (with a decision-threshold slider)."""
import numpy as np
import plotly.express as px
import streamlit as st

from src.cached import train_logistic
from src.config import COLORS, POSITIVE, NEGATIVE
from src.modeling import (
    PENALTY_CHOICES, all_metrics, split_summary, threshold_sweep,
)
from src.plots import confusion_matrix_fig, roc_curve_fig, style, threshold_sweep_fig
from src.ui import metric_cards, pct, show_chart, show_table, tradeoff_message

C_OPTIONS = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]


def render(splits):
    """Draw the tab and return the validation results for the comparison tab."""
    st.header("Logistic Regression")
    st.write(f"Predicts whether a film gets a U.S. theatrical release (**{POSITIVE}** vs. "
             f"**{NEGATIVE}**) from its runtime, festival history, genre, language, origin "
             "and crew size. Scores below are on the **validation set**.")

    with st.expander("Data split and modelling notes"):
        show_table(split_summary(splits).style.format(
            {"Films": "{:,}", "Released": "{:,}", "Release rate": "{:.1%}"}))
        st.markdown(
            "- Stratified split, so every part has the same release rate.\n"
            "- Imputers, scaler and one-hot encoder are **fitted on training data only**.\n"
            "- `class_weight='balanced'` makes mistakes on the smaller *Released* class count more.\n"
            "- Rare categories (fewer than 30 training films) are pooled into one bucket.\n"
            "- Leaky columns (`us_theatrical`, `us_theatrical_within_2yrs`, release dates, "
            "`vote_count`) and identifiers are excluded.")

    # ---- controls ---------------------------------------------------------
    c1, c2, c3 = st.columns([1.3, 1, 1.3])
    penalty = c1.radio("Regularization", PENALTY_CHOICES, index=1, key="lr_penalty",
                       help="L2 shrinks all coefficients; L1 can set some exactly to zero "
                            "(automatic feature selection); None fits freely.")
    unpenalized = penalty.startswith("None")
    C = c2.select_slider("Strength: C (smaller = stronger)", options=C_OPTIONS, value=1.0,
                         key="lr_C", disabled=unpenalized)
    threshold = c3.slider("Decision threshold", 0.10, 0.90, 0.50, 0.01, key="lr_threshold",
                          help="A film is predicted 'Released' when its probability is at or "
                               "above this value. Moving it does NOT retrain the model.")

    # ---- fit once, then re-score at any threshold -------------------------
    proba, coefs = train_logistic(splits, penalty, C)   # cached
    y_val = splits["y_val"]
    metrics = all_metrics(y_val, proba, threshold)
    baseline = all_metrics(y_val, proba, 0.50)

    metric_cards(metrics, baseline)
    st.info(tradeoff_message(metrics, threshold))

    left, right = st.columns(2)
    with left:
        show_chart(confusion_matrix_fig(metrics["confusion_matrix"]))
    with right:
        show_chart(roc_curve_fig(y_val, proba, metrics["ROC AUC"], threshold, "Logistic regression"))

    sweep = threshold_sweep(y_val, proba, np.round(np.arange(0.10, 0.901, 0.01), 2))
    show_chart(threshold_sweep_fig(sweep, threshold))

    # ---- coefficients -------------------------------------------------------
    st.subheader("What drives the predictions?")
    st.caption("Numeric predictors are standardized, so a coefficient is the change in the "
               "log-odds of release per +1 standard deviation. For categories it is the effect "
               "of being in that category (vs. not). Positive = raises the chance of release.")
    if unpenalized:
        st.warning("Unpenalized coefficients with one-hot categories can be unstable "
                   "(categories overlap with the intercept). Choose L2 for steadier interpretation.")
    if penalty.startswith("L1"):
        zeros = int((coefs["coefficient"] == 0).sum())
        st.success(f"L1 regularization set **{zeros} of {len(coefs)}** coefficients to exactly zero.")

    top_n = st.slider("Number of coefficients to show", 5, 30, 15, key="lr_topn")
    top = coefs[coefs["coefficient"] != 0].head(top_n).iloc[::-1].copy()
    top["Effect"] = np.where(top["coefficient"] > 0, f"Raises chance of {POSITIVE}",
                             f"Lowers chance of {POSITIVE}")
    fig = px.bar(top, x="coefficient", y="feature", orientation="h", color="Effect",
                 color_discrete_map={f"Raises chance of {POSITIVE}": COLORS[POSITIVE],
                                     f"Lowers chance of {POSITIVE}": COLORS[NEGATIVE]},
                 hover_data={"odds_ratio": ":.2f", "coefficient": ":.3f"})
    fig.update_xaxes(title="Coefficient (log-odds)")
    fig.update_yaxes(title=None)
    show_chart(style(fig, f"Top {top_n} coefficients by size", height=max(380, 26 * top_n + 120)))

    with st.expander("All coefficients (with odds ratios)"):
        show_table(coefs[["feature", "coefficient", "odds_ratio"]].rename(
            columns={"feature": "Feature", "coefficient": "Coefficient", "odds_ratio": "Odds ratio"}))

    settings = "unpenalized" if unpenalized else f"{penalty.split()[0]}, C={C:g}"
    return {"name": "Logistic Regression", "settings": f"{settings}, threshold {threshold:.2f}",
            "metrics": metrics, "proba": proba, "threshold": threshold}

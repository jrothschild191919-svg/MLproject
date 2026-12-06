"""Film ML Dashboard: run with  `streamlit run app.py`"""
import streamlit as st

st.set_page_config(page_title="Film ML Dashboard", page_icon="🎬", layout="wide")

from src import ui
from src.cached import MissingModels, get_data
from src.config import DATA_PATH, TARGET_BINARY, TARGET_TEXT
from tabs import (
    comparison_tab, eda_tab, explorer_tab, kmeans_tab, knn_tab, logistic_tab, overview_tab, predictor_tab,
)

ui.reset_chart_counter()
ui.inject_css()

try:
    df = get_data()
except FileNotFoundError:
    st.error(f"Data file not found: `{DATA_PATH}`. Put your CSV at `data/full_data.csv`.")
    st.stop()
except ValueError as err:
    st.error(str(err))
    st.stop()

with st.sidebar:
    st.markdown("## 🎬 Film ML Dashboard")
    st.caption("The Reel Deal: From Film Festivals to the Big Screen")
    st.markdown("**Group 4**  \n" + "  \n".join(ui.TEAM))
    st.divider()
    st.metric("Festival films", f"{len(df):,}")
    st.metric("Released within 2 years", f"{df[TARGET_BINARY].mean():.1%}")
    st.caption(f"Target: {TARGET_TEXT}.")
    st.divider()
    st.markdown(
        "**Tabs**\n"
        "- **Overview**: headline findings and the chosen models\n"
        "- **EDA**: filter and explore the data\n"
        "- **Logistic Regression / KNN**: explore each model's tuning\n"
        "- **Model Comparison**: chosen models, head to head\n"
        "- **Predictor**: score any film, 100× films, *Obsession*\n"
        "- **K-Means**: release-path archetypes\n"
        "- **Data**: search, sort by box office, download")
    st.divider()
    if st.button("Clear cache"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

st.title("🎬 Film ML Dashboard")
st.markdown("#### The Reel Deal: From Film Festivals to the Big Screen")
st.caption("Group 4: " + " · ".join(ui.TEAM))

try:
    lr_result = logistic_tab.chosen_result(df)
except MissingModels as err:
    st.error(str(err))
    st.stop()
lr_result["df"] = df
knn_result = knn_tab.chosen_result(df)

(t_over, t_eda, t_lr, t_knn, t_cmp, t_pred, t_km, t_data) = st.tabs(
    ["🏠 Overview", "📊 EDA", "📈 Logistic Regression", "🧭 KNN", "⚖️ Model Comparison", "🔮 Predictor",
     "🧩 K-Means", "🗂️ Data"])
with t_over:
    overview_tab.render(df, lr_result, knn_result)
with t_eda:
    eda_tab.render(df)
with t_lr:
    logistic_tab.render(df)
with t_knn:
    knn_tab.render(df)
with t_cmp:
    comparison_tab.render(lr_result, knn_result)
with t_pred:
    predictor_tab.render(df, lr_result)
with t_km:
    kmeans_tab.render()
with t_data:
    explorer_tab.render(df)

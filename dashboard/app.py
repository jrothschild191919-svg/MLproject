"""Film Distribution Dashboard: run with  `streamlit run app.py`"""
import streamlit as st

st.set_page_config(page_title="Film Distribution Dashboard", page_icon="🎬", layout="wide")

from src import ui
from src.cached import get_data, get_splits
from src.config import DATA_PATH, POSITIVE
from tabs import comparison_tab, eda_tab, kmeans_tab, knn_tab, logistic_tab

ui.reset_chart_counter()

st.title("🎬 Film Distribution Dashboard")
st.caption("What separates films that get a U.S. theatrical release from those that don't? "
           "Explore the data, fit two classifiers, and discover film archetypes.")

try:
    df = get_data()
except FileNotFoundError:
    st.error(f"Data file not found: `{DATA_PATH}`. Put your CSV at `data/full_data.csv`.")
    st.stop()
except ValueError as err:
    st.error(str(err))
    st.stop()

splits = get_splits(df)

tab_eda, tab_lr, tab_knn, tab_km, tab_cmp = st.tabs(
    ["📊 EDA", "📈 Logistic Regression", "🧭 KNN", "🧩 K-Means", "⚖️ Model Comparison"])

with tab_eda:
    eda_tab.render(df)
with tab_lr:
    lr_result = logistic_tab.render(splits)
with tab_knn:
    knn_result = knn_tab.render(splits, lr_result)
with tab_km:
    kmeans_tab.render(df)
with tab_cmp:
    comparison_tab.render(lr_result, knn_result)

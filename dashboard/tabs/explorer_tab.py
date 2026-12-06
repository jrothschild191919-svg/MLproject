"""Tab: Data explorer: search, filter, sort (incl. highest grossing) and download the films."""
import streamlit as st

from src.config import NEGATIVE, POSITIVE, TARGET

COLUMNS = {  # column: display name
    "title": "Title",
    "premiere_year": "Premiere year",
    TARGET: "Released within 2 yrs",
    "worldwide_gross": "Worldwide gross (USD)",
    "domestic_gross": "U.S. gross (USD)",
    "budget": "Budget (USD)",
    "bom_distributor": "Distributor (BOM)",
    "us_theatrical": "U.S. theatrical date",
    "primary_genre": "Primary genre",
    "genres_tmdb": "All genres",
    "origin_countries_names": "Origin countries",
    "language_name": "Language",
    "first_festival_label": "First festival",
    "first_festival_date": "First festival date",
    "festival_group": "Festival group",
    "n_festivals": "# festivals",
    "runtime_tmdb": "Runtime (min)",
    "n_directors": "# directors",
    "n_writers": "# writers",
    "n_producers": "# producers",
    "tmdb_id": "TMDb id",
}
DEFAULT_COLS = ["title", "premiere_year", TARGET, "worldwide_gross", "primary_genre", "origin_countries_names",
                "language_name", "first_festival_label", "n_festivals"]
SORTS = {
    "Highest grossing (worldwide)": ("worldwide_gross", False),
    "Highest grossing (U.S.)": ("domestic_gross", False),
    "Newest first": ("premiere_year", False),
    "Oldest first": ("premiere_year", True),
    "Most festivals": ("n_festivals", False),
    "Title A to Z": ("title", True),
}
MONEY = {"Worldwide gross (USD)", "U.S. gross (USD)", "Budget (USD)"}


def render(df):
    st.header("Data explorer")
    st.write("Search and filter the films behind every chart, sort them (for example by box office), then download "
             "exactly what you see. Box office comes from Box Office Mojo and exists for "
             f"{df['worldwide_gross'].notna().sum():,} of the {len(df):,} films.")

    with st.container(border=True):
        a, b, c = st.columns([2, 1, 1])
        query = a.text_input("Search titles", placeholder="e.g. Parasite", key="dx_query")
        status = b.multiselect("Released within 2 yrs", [POSITIVE, NEGATIVE], key="dx_status")
        groups = c.multiselect("Festival group", sorted(df["festival_group"].unique()), key="dx_group")
        a, b, c, d = st.columns([2, 1.2, 1, 1])
        festival = a.multiselect("First festival", df["first_festival_label"].value_counts().index.tolist(),
                                 key="dx_fest")
        lo, hi = int(df["premiere_year"].min()), int(df["premiere_year"].max())
        years = b.slider("Premiere year", lo, hi, (lo, hi), key="dx_years")
        min_fest = c.number_input("At least this many festivals", 1, 70, 1, key="dx_minfest")
        only_bo = d.toggle("Only films with box office", value=False, key="dx_onlybo")

    mask = df["premiere_year"].between(*years) & (df["n_festivals"] >= min_fest)
    if query:
        mask &= df["title"].str.contains(query, case=False, na=False, regex=False)
    if only_bo:
        mask &= df["worldwide_gross"].notna()
    for col, chosen in [(TARGET, status), ("festival_group", groups), ("first_festival_label", festival)]:
        if chosen:
            mask &= df[col].isin(chosen)
    data = df[mask]

    m = st.columns(4)
    m[0].metric("Matching films", f"{len(data):,}")
    m[1].metric("Released within 2 yrs", f"{int((data[TARGET] == POSITIVE).sum()):,}")
    m[2].metric("Release rate", f"{(data[TARGET] == POSITIVE).mean():.1%}" if len(data) else "n/a")
    m[3].metric("Total worldwide gross", f"${data['worldwide_gross'].sum() / 1e9:,.2f}B")

    s1, s2 = st.columns([1, 3])
    sort_name = s1.selectbox("Sort by", list(SORTS), key="dx_sort")
    cols = s2.multiselect("Columns", list(COLUMNS), default=DEFAULT_COLS, format_func=COLUMNS.get, key="dx_cols")
    sort_col, ascending = SORTS[sort_name]
    view = data.sort_values(sort_col, ascending=ascending, na_position="last")
    shown = cols or DEFAULT_COLS
    if sort_col not in shown:
        shown = shown + [sort_col]
    view = view[shown].rename(columns=COLUMNS)

    config = {
        "Premiere year": st.column_config.NumberColumn(format="%d"),
        "TMDb id": st.column_config.NumberColumn(format="%d"),
        "Runtime (min)": st.column_config.NumberColumn(format="%d"),
        "# festivals": st.column_config.ProgressColumn(
            min_value=0, max_value=int(df["n_festivals"].quantile(0.99)), format="%d"),
    }
    config.update({m_: st.column_config.NumberColumn(format="dollar") for m_ in MONEY})
    st.dataframe(view, hide_index=True, height=540, column_config=config)
    st.download_button("⬇️ Download these films (CSV)", view.to_csv(index=False), file_name="films_filtered.csv",
                       mime="text/csv", key="dx_dl")

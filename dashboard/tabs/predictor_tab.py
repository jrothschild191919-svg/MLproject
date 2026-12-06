"""Tab: Film predictor. Describe a film (or load a real one) and score it with the two CHOSEN
models; see why logistic regression scored it that way and which real films KNN compares it to.
Also: the 'made 100x their budget' films and an Obsession (2026) case study."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.cached import get_knn_index, get_lr_chosen_pipe, get_lr_index, knn_pipe
from src.config import COLORS, FEATURE_LABELS, MODEL_COLORS, NEGATIVE, POSITIVE, TARGET, TARGET_BINARY
from src.modeling import CHOSEN_KNN, LR_NUMERIC, festival_cols, genre_cols, knn_features, lr_features, origin_cols
from src.names import country_name, language_name
from src.plots import gauge_fig, style
from src.ui import show_chart, show_table

P = "pred_"
NONE = "Describe a new film"
OBSESSION = "★ Obsession (2026), not in the dataset"
NUMBERS = {  # key: (label, min, max)
    "runtime_tmdb": ("Runtime (min)", 1, 400),
    "premiere_year": ("Premiere year", 1920, 2030),
    "n_festivals": ("# festivals (all, KNN only)", 1, 70),
    "n_directors": ("# directors", 0, 60),
    "n_writers": ("# writers", 0, 40),
    "n_producers": ("# producers", 0, 30),
}
WHATIF = ["runtime_tmdb", "premiere_year", "n_festivals", "n_producers", "n_writers", "n_directors"]

# Obsession (2026), dir. Curry Barker. Public facts as of Dec 2026 (see the Sources expander).
OBSESSION_PROFILE = {
    "genres": ["Horror", "Thriller"], "runtime_tmdb": 108, "premiere_year": 2025, "language": "en",
    "origins": ["US"], "n_directors": 1, "n_writers": 1, "n_producers": 3, "n_festivals": 10,
    "festivals": ["Toronto International Film Festival", "Fantastic Fest", "Sitges Film Festival",
                  "South by Southwest Film Festival", "Moscow International Film Festival"],
}
# "13 Movies That Made 100 Times Their Budget" (MovieMaker, Aug 2026): article figures.
HUNDRED_X = [
    ("The Blair Witch Project", 1999, 2667, "under $1M", "$248.6M"),
    ("Super Size Me", 2004, 9372, "$65K", "$22M"),
    ("Napoleon Dynamite", 2004, 8193, "$400K", "$46.1M"),
    ("Paranormal Activity", 2009, 23827, "$15K ($215K after Paramount)", "$194.2M"),
    ("Once", 2007, 5723, "$150K", "$23.3M"),
]
NOT_ELIGIBLE = ("Mad Max (1979), Halloween (1978), The Texas Chain Saw Massacre (1974), Gone with the Wind (1939), "
                "American Graffiti (1973), Friday the 13th (1980) and Rocky (1976) have no festival record in the "
                "data (the dataset only contains festival films; the 'Halloween' in it is the 2018 film). "
                "Obsession (2026) premiered after the data was built, so it gets its own case study below.")


# ----------------------------------------------------------------------------
# Building a feature row
# ----------------------------------------------------------------------------
def _names(cols, prefix):
    return [c[len(prefix):] for c in cols]


def profile_from_row(row, df):
    return {
        "genres": [g for g in _names(genre_cols(df), "genre_") if row[f"genre_{g}"] == 1],
        "festivals": [f for f in _names(festival_cols(df), "fest_") if row[f"fest_{f}"] == 1],
        "origins": [o for o in _names(origin_cols(df), "origin_") if row[f"origin_{o}"] == 1],
        "language": row["original_language"],
        **{k: int(row[k]) if pd.notna(row[k]) else 0 for k in NUMBERS},
    }


def feature_row(profile, df):
    """One-row DataFrame holding every LR and KNN feature for a profile."""
    row = {c: 0 for c in set(lr_features(df)) | set(knn_features(df))}
    for k in NUMBERS:
        row[k] = profile[k]
    row["n_festivals"] = max(profile["n_festivals"], len(profile["festivals"]), 1)
    for g in profile["genres"]:
        row[f"genre_{g}"] = 1
    for f in profile["festivals"]:
        row[f"fest_{f}"] = 1
    for o in profile["origins"]:
        row[f"origin_{o}"] = 1
    row["n_genres"] = len(profile["genres"])
    row["is_documentary"] = int("Documentary" in profile["genres"])
    row["is_us_production"] = int("US" in profile["origins"])
    row["is_english"] = int(profile["language"] == "en")
    return pd.DataFrame([row])


def predict(profile, df, exclude_index=None):
    """P(release) from both chosen models. If the film is in KNN's training data, it is left out of
    its own neighbourhood (otherwise KNN just looks up the answer)."""
    x = feature_row(profile, df)
    lr = get_lr_chosen_pipe()
    p_lr = float(lr.predict_proba(x[lr_features(df)])[0, 1])
    knn = knn_pipe(df, **CHOSEN_KNN)
    xs = knn.named_steps["scaler"].transform(x[knn_features(df)])
    nn = knn.named_steps["knn"]
    k = nn.n_neighbors
    dist, idx = nn.kneighbors(xs, n_neighbors=k + 1)
    train_index = get_knn_index(df)["train"]
    ids = train_index[idx[0]]
    keep = [i for i, t in enumerate(ids) if t != exclude_index][:k]
    labels = df.loc[ids[keep], TARGET_BINARY].to_numpy()
    return p_lr, float(labels.mean()), ids[keep], dist[0][keep]


# ----------------------------------------------------------------------------
# Widgets
# ----------------------------------------------------------------------------
def _typical(df):
    return {"genres": ["Drama"], "festivals": [], "origins": ["US"], "language": "en",
            "runtime_tmdb": 95, "premiere_year": 2024, "n_festivals": 1, "n_directors": 1, "n_writers": 1,
            "n_producers": 1}


def _to_state(profile):
    for k, v in profile.items():
        st.session_state[P + k] = v


def _on_pick(df, options):
    choice = st.session_state[P + "film"]
    if choice == OBSESSION:
        _to_state(OBSESSION_PROFILE)
    elif choice == NONE:
        _to_state(_typical(df))
    else:
        _to_state(profile_from_row(df.loc[options[choice]], df))


def _inputs(df):
    if P + "runtime_tmdb" not in st.session_state:
        _to_state(_typical(df))
    options = {f"{r.title} ({int(r.premiere_year)}) · #{r.tmdb_id}": i
               for i, r in df[["title", "premiere_year", "tmdb_id"]].iterrows()}
    st.selectbox("Load a film (type to search), or describe your own below", [NONE, OBSESSION] + sorted(options),
                 key=P + "film", on_change=_on_pick, args=(df, options))
    langs = df["original_language"].value_counts().index.tolist()
    with st.container(border=True):
        a, b, c = st.columns([1.4, 1.6, 1.2])
        a.multiselect("Genres", _names(genre_cols(df), "genre_"), key=P + "genres")
        b.multiselect("Top-40 festivals played", _names(festival_cols(df), "fest_"), key=P + "festivals")
        c.multiselect("Origin countries (top 20)", _names(origin_cols(df), "origin_"), key=P + "origins",
                      format_func=country_name)
        cols = st.columns(len(NUMBERS) + 1)
        cols[0].selectbox("Original language", langs, key=P + "language", format_func=language_name)
        for col, (k, (label, lo, hi)) in zip(cols[1:], NUMBERS.items()):
            col.number_input(label, lo, hi, step=1, key=P + k)
        st.caption("Derived automatically: # genres, documentary (Documentary genre), U.S. production (United States "
                   "among origins) and English-language. Logistic regression ignores the total festival count "
                   "(leakage rule); KNN uses it.")
    return {k: st.session_state[P + k] for k in ["genres", "festivals", "origins", "language", *NUMBERS]}


# ----------------------------------------------------------------------------
# Explanations
# ----------------------------------------------------------------------------
def lr_contributions(x, df):
    pipe = get_lr_chosen_pipe()
    pre, model = pipe[:-1], pipe[-1]
    xt = np.asarray(pre.transform(x[lr_features(df)])).ravel()
    names = pre.get_feature_names_out()
    contrib = xt * model.coef_.ravel()
    groups = {}
    for name, value in zip(names, contrib):
        raw = name.split("__", 1)[1]
        if raw.startswith("genre_"):
            key = "Genres"
        elif raw.startswith("fest_"):
            key = "Festivals played"
        elif raw.startswith("origin_"):
            key = "Origin countries"
        else:
            key = FEATURE_LABELS.get(raw, raw)
        groups[key] = groups.get(key, 0.0) + value
    s = pd.Series(groups)
    return s[s.abs() > 1e-9], float(model.intercept_[0])


def _verdict(p, thr):
    return (POSITIVE, "✅") if p >= thr else (NEGATIVE, "⛔")


def _gauges(p_lr, p_knn, base):
    g = st.columns(2)
    for col, name, p, thr in [(g[0], "Logistic Regression", p_lr, LR_THR), (g[1], "KNN", p_knn, 0.5)]:
        with col:
            show_chart(gauge_fig(p, f"{name}: P(release within 2 years)", reference=base, threshold=thr))
            label, icon = _verdict(p, thr)
            st.markdown(f"{icon} Above or below its threshold of **{thr:.2f}** (black marker): {name} predicts "
                        f"**{label}**.")


LR_THR = 0.39


def render(df, lr_result):
    global LR_THR
    LR_THR = lr_result["threshold"]
    st.header("Film predictor")
    st.write("Score any film with the two **chosen** models. Load a real film or the *Obsession* (2026) preset, or "
             "build your own, then see why logistic regression scored it that way and which real films KNN "
             "compares it to.")
    base = float(df.loc[get_lr_index(df)["train"], TARGET_BINARY].mean())

    profile = _inputs(df)
    picked = st.session_state.get(P + "film", NONE)
    film = None
    if picked not in (NONE, OBSESSION):
        film = df[df["tmdb_id"] == int(picked.rsplit("#", 1)[1])].iloc[0]
    p_lr, p_knn, nn_ids, nn_dist = predict(profile, df, exclude_index=None if film is None else film.name)
    _gauges(p_lr, p_knn, base)
    st.caption(f"The delta compares with the training-period release rate ({base:.1%}).")

    if film is not None:
        nice = {"train": "training", "val": "validation", "test": "test"}
        in_lr = next((nice[s] for s, ix in get_lr_index(df).items() if film.name in ix), None)
        in_knn = next((nice[s] for s, ix in get_knn_index(df).items() if film.name in ix), None)
        st.info(f"**What actually happened:** *{film['title']}*: **{film[TARGET]}** within two years of its first "
                f"festival. Logistic regression sample: {in_lr or 'not in sample'}; KNN sample: "
                f"{in_knn or 'not used (before 2000)'}."
                + (" KNN leaves the film itself out of its neighbours." if in_knn == "training" else ""))

    # ---- why -------------------------------------------------------------------------
    x = feature_row(profile, df)
    st.subheader("Why did logistic regression score it this way?")
    contrib, intercept = lr_contributions(x, df)
    contrib = contrib.reindex(contrib.abs().sort_values().index)
    fig = go.Figure(go.Bar(
        x=contrib.values, y=contrib.index, orientation="h",
        marker_color=[COLORS[POSITIVE] if v > 0 else COLORS[NEGATIVE] for v in contrib.values],
        text=[f"{v:+.2f}" for v in contrib.values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:+.2f} log-odds<extra></extra>"))
    fig.update_xaxes(title="Push on the log-odds of release (green raises, red lowers)", zeroline=True)
    fig.update_yaxes(title=None)
    show_chart(style(fig, "Feature contributions for this film", height=max(340, 34 * len(contrib) + 90)))
    st.caption(f"Contributions plus the intercept ({intercept:+.2f}) give log-odds {intercept + contrib.sum():+.2f}, "
               f"i.e. P = {p_lr:.2f}. Numeric features count from the training average (so an average value adds "
               "about 0); genres, festivals and origins add their Lasso coefficients (many are exactly 0).")

    # ---- what-if -------------------------------------------------------------------------
    st.subheader("What if…?")
    feat = st.selectbox("Vary one number, holding everything else fixed", WHATIF,
                        format_func=lambda f: NUMBERS[f][0], key=P + "whatif")
    lo, hi = NUMBERS[feat][1], NUMBERS[feat][2]
    if feat == "premiere_year":
        lo, hi = 2000, 2026
    else:
        hi = min(hi, int(df[feat].quantile(0.995)))
    grid = np.unique(np.linspace(lo, max(hi, lo + 1), 40).round().astype(int))
    xs = pd.concat([x] * len(grid), ignore_index=True)
    xs[feat] = grid
    if feat == "n_festivals":
        xs[feat] = np.maximum(grid, len(profile["festivals"]))
    knn = knn_pipe(df, **CHOSEN_KNN)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=grid, y=get_lr_chosen_pipe().predict_proba(xs[lr_features(df)])[:, 1],
                             mode="lines+markers", name="Logistic Regression",
                             line=dict(width=3, color=MODEL_COLORS["Logistic Regression"]), marker=dict(size=5)))
    fig.add_trace(go.Scatter(x=grid, y=knn.predict_proba(xs[knn_features(df)])[:, 1], mode="lines+markers",
                             name="KNN", line=dict(width=3, color=MODEL_COLORS["KNN"]), marker=dict(size=5)))
    fig.add_vline(x=float(profile[feat]), line_dash="dot", line_color="grey")
    fig.update_xaxes(title=NUMBERS[feat][0])
    fig.update_yaxes(title="P(release within 2 years)", range=[0, 1])
    show_chart(style(fig, f"Predicted probability as {NUMBERS[feat][0].lower()} changes", 380))
    if feat == "n_festivals":
        st.caption("Logistic regression stays flat: it does not use the total festival count.")

    # ---- neighbours ------------------------------------------------------------------------
    st.subheader("The 5 most similar 2000–2018 films (KNN neighbours)")
    rows = df.loc[nn_ids]
    table = pd.DataFrame({
        "Title": rows["title"].values, "Year": rows["premiere_year"].astype("Int64").values,
        "Outcome": rows[TARGET].values, "Genres": rows["genres_tmdb"].fillna("").str.replace("|", ", ").values,
        "Origin": rows["origin_name"].values, "Language": rows["language_name"].values,
        "First festival": rows["first_festival_label"].values,
        "# festivals": rows["n_festivals"].astype("Int64").values, "Distance": nn_dist})
    st.markdown(f"**{(table['Outcome'] == POSITIVE).sum()} of 5** were released within two years, so KNN gives "
                f"{p_knn:.2f}.")
    show_table(table.style.format({"Distance": "{:.2f}"}).map(
        lambda v: f"color: {COLORS[POSITIVE]}; font-weight: 600" if v == POSITIVE else
        (f"color: {COLORS[NEGATIVE]}" if v == NEGATIVE else ""), subset=["Outcome"]))

    st.divider()
    render_hundred_x(df)
    st.divider()
    render_obsession(df)


def render_hundred_x(df):
    st.subheader("Films that made 100× their budget: what would we have predicted?")
    st.write("From MovieMaker's *13 Movies That Made 100 Times Their Budget*, every film that is in our data "
             "(i.e. played a festival before release).")
    rows = []
    lr_idx, knn_idx = get_lr_index(df), get_knn_index(df)
    for title, year, tmdb_id, budget, gross in HUNDRED_X:
        film = df[df["tmdb_id"] == tmdb_id].iloc[0]
        p_lr, p_knn, _, _ = predict(profile_from_row(film, df), df, exclude_index=film.name)
        rows.append({
            "Film": f"{title} ({year})", "Budget (article)": budget, "Gross (article)": gross,
            "First festival": film["first_festival_label"], "Actual": film[TARGET],
            "LR P(release)": p_lr, "LR predicts": _verdict(p_lr, LR_THR)[0],
            "KNN P(release)": p_knn, "KNN predicts": _verdict(p_knn, 0.5)[0],
            "Used in training?": ", ".join(
                n for n, ix in [("LR", lr_idx["train"].append(lr_idx["val"])), ("KNN", knn_idx["train"])]
                if film.name in ix) or "no (premiered before 2000)",
        })
    t = pd.DataFrame(rows)
    show_table(t.style.format({"LR P(release)": "{:.2f}", "KNN P(release)": "{:.2f}"}).map(
        lambda v: f"color: {COLORS[POSITIVE]}; font-weight: 600" if v == POSITIVE else
        (f"color: {COLORS[NEGATIVE]}" if v == NEGATIVE else ""), subset=["Actual", "LR predicts", "KNN predicts"]))
    hits_lr = (t["LR predicts"] == POSITIVE).sum()
    hits_knn = (t["KNN predicts"] == POSITIVE).sum()
    coefs = pd.Series(get_lr_chosen_pipe()[-1].coef_.ravel(),
                      index=[n.split("__", 1)[1] for n in get_lr_chosen_pipe()[:-1].get_feature_names_out()])
    sundance = coefs.get("fest_Sundance Film Festival", np.nan)
    rank = int((coefs > sundance).sum()) + 1
    n_sundance = int((t["First festival"] == "Sundance Film Festival").sum())
    st.markdown(f"All {len(t)} were released. Logistic regression flags **{hits_lr} of {len(t)}** and KNN "
                f"**{hits_knn} of {len(t)}**. {n_sundance} of the {len(t)} premiered at Sundance, whose coefficient "
                f"in the chosen model is {sundance:+.2f} (odds × {np.exp(sundance):.2f}), the #{rank} largest "
                f"positive effect of {len(coefs)}.")
    st.caption("Caveats: these films were in the training years, so this is a sanity check rather than a fresh test "
               "(KNN leaves each film out of its own neighbourhood; one film barely moves the logistic coefficients). "
               "The models predict *getting* a U.S. theatrical release, not how much a film earns. " + NOT_ELIGIBLE)


def _top_drivers(profile, df, positive=True, n=3):
    pipe = get_lr_chosen_pipe()
    x = feature_row(profile, df)[lr_features(df)]
    contrib = pd.Series(np.asarray(pipe[:-1].transform(x)).ravel() * pipe[-1].coef_.ravel(),
                        index=[n_.split("__", 1)[1] for n_ in pipe[:-1].get_feature_names_out()])
    contrib = contrib[contrib > 0.005] if positive else contrib[contrib < -0.005]
    top = contrib.sort_values(ascending=not positive).head(n)
    if top.empty:
        return "nothing in particular"

    words = {"is_english": "being English-language", "is_us_production": "being a U.S. production",
             "is_documentary": "being a documentary", "premiere_year": "its recent premiere year",
             "runtime_tmdb": "its runtime", "n_genres": "its number of genres",
             "n_directors": "its number of directors", "n_writers": "its number of writers",
             "n_producers": "its number of producers"}

    def nice(f):
        for pre, lab in [("fest_", "playing "), ("genre_", "the genre "), ("origin_", "origin ")]:
            if f.startswith(pre):
                v = f[len(pre):]
                return lab + (country_name(v) if pre == "origin_" else v)
        return words.get(f, f)
    return ", ".join(f"{nice(f)} ({v:+.2f})" for f, v in top.items())


def render_obsession(df):
    st.subheader("Case study: *Obsession* (2026)")
    o = OBSESSION_PROFILE
    p_lr, p_knn, nn_ids, _ = predict(o, df)
    a, b = st.columns([1, 1.3])
    with a:
        st.markdown(
            "Curry Barker's feature debut (written, directed and edited by him) cost about **$750K** and has grossed "
            "**$443M+**, more than 400× its budget. It premiered in TIFF's Midnight Madness section in Sept 2025, "
            "Focus Features bought worldwide rights, and it opened in U.S. theaters on **15 May 2026**, about eight "
            "months after its first festival, so its true outcome is **Released**.")
        profile = pd.DataFrame({"Characteristic": [
            "Genres", "Runtime", "Premiere year", "Language / origin", "Directors / writers / producers",
            "Top-40 festivals", "Festivals in total"],
            "Value": [", ".join(o["genres"]), f"{o['runtime_tmdb']} min", str(o["premiere_year"]), "English / United States",
                      f"{o['n_directors']} / {o['n_writers']} / {o['n_producers']}", ", ".join(o["festivals"]),
                      f"about {o['n_festivals']} (also Golden Horse, Calgary Underground, Miami, SIFF, MSPIFF)"]})
        show_table(profile)
    with b:
        g = st.columns(2)
        for col, name, p, thr in [(g[0], "Logistic Regression", p_lr, LR_THR), (g[1], "KNN", p_knn, 0.5)]:
            with col:
                show_chart(gauge_fig(p, name, threshold=thr))
                label, icon = _verdict(p, thr)
                st.markdown(f"{icon} **{label}** (threshold {thr:.2f})")
        nn = df.loc[nn_ids]
        st.markdown("**KNN's 5 closest films:** " + "; ".join(
            f"*{r.title}* ({int(r.premiere_year)}, {'released' if r[TARGET_BINARY] else 'not released'})"
            for _, r in nn.iterrows()))
    agree = _verdict(p_lr, LR_THR)[0] == POSITIVE and _verdict(p_knn, 0.5)[0] == POSITIVE
    st.info(("**Both models would have predicted a U.S. theatrical release**" if agree else
             "**The models disagree or miss here**") +
            f" (logistic regression {p_lr:.2f}, KNN {p_knn:.2f}). In the logistic model the biggest pushes up come "
            f"from {_top_drivers(o, df, positive=True)}, and the biggest pushes down from "
            f"{_top_drivers(o, df, positive=False)}. The models can say a theatrical release was likely or not; "
            "nothing in them could foresee a $443M run, which is a box-office question they were not built to "
            "answer.")
    with st.expander("Sources and assumptions"):
        st.markdown(
            "- Budget and gross: [MovieMaker, 13 Movies That Made 100 Times Their Budget]"
            "(https://www.moviemaker.com/13-movies-that-made-100-times-their-budget/)\n"
            "- TIFF premiere and Focus Features acquisition: [TheWrap](https://www.thewrap.com/obsession-toronto-"
            "international-film-festival-acquired-focus-features/)\n"
            "- U.S. release date 15 May 2026: [Dread Central](https://www.dreadcentral.com/news/548795/curry-barkers-"
            "obsession-dated-for-u-s-release-in-spring-2026)\n"
            "- Genres (Horror, Thriller) and producer credits: [IMDbPro](https://pro.imdb.com/title/tt37287335/), "
            "[Box Office Mojo](https://www.boxofficemojo.com/title/tt37287335/credits)\n"
            "- Festivals (Fantastic Fest, Sitges, SXSW, Moscow, Golden Horse and others): [SIFF](https://www.siff.net/"
            "festival/obsession), [Calgary Underground](https://www.calgaryundergroundfilm.org/2026/obsession/), "
            "[Miami Film Festival](https://miamifilmfestival.com/program/event/obsession)\n"
            "- Runtime 108 min (sources range 108 to 110); premiere year 2025 (TIFF); 3 credited producers "
            "(IMDbPro). Load the preset at the top of this tab to change any of these.")

# 🎬 Film ML Dashboard

DS 6021 final project: Jaden Rothschild, Jonathan Sutkus, Rowan Rosenblum, Aryan Thodupunuri, Cameron Barlow.

An interactive Streamlit + Plotly dashboard. **Every model decision matches the project notebooks**
(`logistic_regression.ipynb`, `knn_model.ipynb`, `kmeans_archetypes.ipynb`) and therefore the slides.

| Tab | What it does |
|---|---|
| Overview | Team, headline numbers, release rate by segment, chosen models' test scores, methodology |
| EDA | Filters; release rate by genre / festival / country / language (two-colour scale = number of films); trends; distributions with hover %; correlations |
| Logistic Regression | Explore the notebook's full tuning grid (film-only vs. film + festival; standard / ridge / lasso; C); validation metrics, PR / ROC / threshold charts, coefficients; the chosen model and why each setting was picked |
| KNN | Explore K, Euclidean vs. Manhattan, uniform vs. distance; 5-fold CV curves; test metrics; the chosen model and why |
| Model Comparison | The two chosen models on their own test sets (as in the slides) and head to head on the same films |
| Predictor | Score any film; per-feature explanation; what-if curve; nearest real films; the "100× budget" films; *Obsession* (2026) case study |
| K-Means | Release-path archetypes of ~95,000 U.S.-released films (K = 5), PCA map with loadings explained in words |
| Data | Search, filter, sort by highest grossing, download |

**Target:** `us_theatrical_within_2yrs`, a U.S. theatrical release within two years of the film's first festival.

| | Logistic regression | KNN |
|---|---|---|
| Split | first-festival year: train ≤ 2018, validation 2019–2020, test 2021–2024 | premiere year: train 2000–2018 (5-fold CV), test 2019–2024 |
| Features | film + festival indicators (88), no `n_festivals` | 88 incl. `n_festivals`, standardized |
| Chosen | Lasso (saga), C = 1, threshold 0.39 (best validation F1); test ROC AUC 0.87, PR AUC 0.65 | K = 5, Euclidean, uniform, threshold 0.5; test balanced accuracy 0.72 |

## Project structure

```
film-dashboard/
├── app.py                 # entry point: page setup + tabs
├── requirements.txt
├── .gitignore
├── README.md
├── .streamlit/config.toml # theme (teal accent, light)
├── data/full_data.csv     # the dataset
├── src/                   # logic (no UI), easy to test
│   ├── config.py          # column lists, colours, labels  <- edit this first
│   ├── data.py            # loading + derived columns
│   ├── modeling.py        # split, pipelines, metrics (LR + KNN)
│   ├── clustering.py      # K-Means helpers
│   ├── plots.py           # shared Plotly figures
│   ├── ui.py              # small Streamlit helpers
│   └── cached.py          # cached model training
└── tabs/                  # one file per tab
    ├── overview_tab.py  eda_tab.py  logistic_tab.py  knn_tab.py  comparison_tab.py
    ├── predictor_tab.py  kmeans_tab.py  explorer_tab.py
```

## Rebuilding the data and models

`data/path_features.csv`, `data/box_office.csv` and `data/models/` are generated from the repo's
`data/csv/` exports and committed so the app starts instantly. To rebuild them (e.g. after the data changes):

```bash
python scripts/build_data.py      # path features + box office (about 1 minute)
python scripts/build_models.py    # LR tuning grid + chosen pipeline, KNN CV grid (about 5–15 minutes)
```
The saga-Lasso fits take about a minute each, which is why they are pre-computed. The saved models need
the scikit-learn version pinned in `requirements.txt`; if you change it, rerun `build_models.py`.

## Run locally

```bash
cd film-dashboard
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
The app opens at http://localhost:8501.

## Publish on GitHub

**With git (terminal):** create an empty repository on github.com (no README), then:
```bash
cd film-dashboard
git init
git add .
git commit -m "Film distribution dashboard"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```
**Without git:** create the repository on github.com → *Add file → Upload files* → drag in the *contents* of the
folder (keep the `src/`, `tabs/`, `data/`, `.streamlit/` folders) → *Commit changes*. Note: hidden files such as
`.gitignore` may not be picked up by drag-and-drop; add it via *Add file → Create new file* if needed.

## Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with GitHub (authorize access to your repository).
2. Click **Create app** (or **New app**) → *Deploy a public app from GitHub*.
3. Choose your repository, branch `main`, and set **Main file path** to `app.py`.
4. Open **Advanced settings** and pick Python 3.12 (or 3.11).
5. Click **Deploy**. The first build installs `requirements.txt` (a few minutes). Then share the `*.streamlit.app` URL.

Pushing new commits to `main` redeploys automatically.

## Data notes (EDA display columns)

The CSV has no `release_label`, `festival_group` or `n_countries` columns, so `src/data.py` derives them:

* `release_label` = **Released** if `us_theatrical` has a date, otherwise **Not Released**.
* `festival_group` = bucket of the film's first festival (`fest40`); edit `FESTIVAL_GROUPS` in `src/config.py`.
* `n_countries` = number of countries in `origin_country` (e.g. `US|GB` → 2); `origin_country_first` = `origin_first`.

Excluded from all models: `us_theatrical`, `us_theatrical_within_2yrs`, `first_theatrical`, `first_theatrical_cc`,
`us_digital`, `earliest_any`, `vote_count`, and identifiers.

## Troubleshooting

* *"Data file not found"* – make sure the CSV is at `data/full_data.csv`.
* *App is slow the first time* – models are cached after the first run; KNN with Manhattan distance takes ~10 s once.
* *Cloud build fails* – check the build log for the package it names and confirm `requirements.txt` is at the repo root.

# 🎬 Film Distribution Dashboard

An interactive Streamlit + Plotly dashboard exploring which films receive a U.S. theatrical release.

| Tab | What it does |
|---|---|
| EDA | Filters, summary cards, release rates by genre / festival group / country / language, trends, distributions |
| Logistic Regression | Predicts *Released* vs *Not Released*; L1 / L2 / none; decision-threshold slider; coefficients |
| KNN | Adjustable K, distance metric, weighting; performance across K |
| K-Means | Descriptive film archetypes (never fitted on outcome variables) |
| Model Comparison | Logistic Regression vs. KNN on the same validation set |

## Project structure

```
film-dashboard/
├── app.py                 # entry point: page setup + tabs
├── requirements.txt
├── .gitignore
├── README.md
├── .streamlit/config.toml # theme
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
    ├── eda_tab.py  logistic_tab.py  knn_tab.py  kmeans_tab.py  comparison_tab.py
```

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

## Data notes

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

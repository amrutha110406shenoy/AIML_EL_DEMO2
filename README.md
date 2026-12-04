# Symptoscope: AI Disease Prediction System

A Django web application that predicts likely diseases from reported symptoms using five machine-learning models and a soft-voting ensemble. It explains every prediction, triages it by urgency, and ships with a leakage-free benchmark of all its models.

> **Not a medical device.** This is an academic machine-learning project. Predictions are not a diagnosis.

![Home](docs/screenshots/home.jpg)

## Features

| Page | What it does |
|---|---|
| **Diagnose** (`/predict/`) | Searchable picker for 131 symptoms. As you select, a live panel shows how many of the 41 diseases still fit and suggests symptoms that commonly co-occur. Choose any of 6 models. |
| **Report** (`/report/<uuid>/`) | Top prediction with a confidence gauge, a top-5 differential diagnosis, a consensus panel showing how each model voted, an explanation (supporting symptoms, symptoms that don't fit, what else to check), urgency triage, the right specialist, and precautions. Printable as a PDF. Low-confidence and low-input warnings. |
| **History** (`/history/`) | Every report, with urgency mix, most frequent predictions and CSV export. Guests get per-session history; signing up or logging in moves those reports into the account. |
| **Model Lab** (`/model-lab/`) | The leakage experiment, robustness curves (accuracy as symptoms are hidden), full leaderboard, interactive 41×41 confusion heatmap, and Random Forest feature importance. |
| **Data Explorer** (`/data/`) | A data-quality audit of the source CSVs, distribution charts, and a symptom → disease lookup. |
| **Disease Library** (`/diseases/`) | All 41 conditions, filterable by body system, each with a symptom signature, triage level, precautions and look-alike diseases (Jaccard similarity). |
| **About** (`/about/`) | Pipeline, algorithms, tech stack, limitations, and REST API docs. |
| **REST API** | `GET /api/symptoms/`, `GET /api/suggest/?s=…`, `POST /api/predict/` (JSON). |
| **Accounts** | Sign up, log in, log out (Django auth). Admin at `/admin/`. |

| Diagnose | Report |
|---|---|
| ![Diagnose](docs/screenshots/diagnose.jpg) | ![Report](docs/screenshots/report.jpg) |

## The machine-learning part

### The 100% trap

`dataset/training.csv` has **4,920 rows but only 304 unique symptom profiles: 93.8% are exact duplicates.** With a random train/test split, 100% of test rows also appear in the training set, so every model scores ~100% without having learned anything general. The original version of this project evaluated that way.

This version:

1. **De-duplicates** the data before training and evaluation.
2. Uses **stratified 5-fold cross-validation** on the 304 unique profiles, so no test profile is ever seen in training.
3. **Hides symptoms at random** (keeping 100 / 75 / 50 / 25% of each test profile's symptoms) to simulate real patients who don't report everything. All models see the identical masked rows.

### Results

| Model | Accuracy | Macro-F1 | Top-1 @ 50% symptoms | Top-1 @ 25% | Top-3 @ 25% |
|---|---|---|---|---|---|
| Soft-Voting Ensemble | 100.0% | 100.0% | 77.6% | 30.6% | 59.9% |
| **Random Forest** | 100.0% | 100.0% | **86.5%** | **48.0%** | **81.2%** |
| Support Vector Machine | 100.0% | 100.0% | 79.6% | 25.0% | 39.1% |
| K-Nearest Neighbors | 100.0% | 100.0% | 80.6% | 25.7% | 31.9% |
| Gaussian Naive Bayes | 100.0% | 100.0% | 73.4% | 27.0% | 40.8% |
| Decision Tree | 62.2% | 58.0% | 34.9% | 17.8% | 22.0% |

With all symptoms present, the classes are cleanly separable and most models saturate. The masked columns are where models actually differ. **Random Forest** is the most robust, so the app picks it as the default automatically (highest mean top-1 accuracy across masking levels). The unweighted ensemble does *not* win: it gives the brittle Decision Tree an equal vote.

![Model Lab](docs/screenshots/model-lab.jpg)

### Data cleaning (see `/data/`)

- 4,616 duplicate rows → removed
- Column `fluid_overload` is always 0 (its twin `fluid_overload.1` holds the data) → hidden from the picker
- Trailing whitespace in labels (`"Diabetes "`) → normalised
- `hemmorhoids` vs `hemorrhoids` across files → aliased
- Missing precautions → blanks skipped

`dataset/disease_meta.csv` is a hand-curated table (body system, specialist, urgency) added for triage. It is not used by the models.

## Project structure

```
DiseasePrediction/
  ml.py                 # ML engine: training, evaluation, prediction, explanations, suggestions
  views.py              # pages + JSON API
  models.py             # Prediction model (UUID primary key), guest-report claiming on login
  forms.py              # server-side validation of every input
  tests.py              # 15 tests: engine, pages, permissions, API, CSV-injection safety
  management/commands/train_models.py
dataset/                # training data, descriptions, precautions, curated metadata
templates/              # 10 pages + partials
static/css, static/js   # design system, symptom picker, charts (Chart.js, vendored)
trained_models/         # engine.joblib cache (auto-built, git-ignored)
```

## Run it

Tested on Python 3.13.

```bash
pip install -r requirements.txt
python manage.py migrate
python manage.py train_models     # optional; otherwise the first request trains (~12 s)
python manage.py runserver
```

Open http://127.0.0.1:8000. Create an admin user with `python manage.py createsuperuser`.

Run the tests:

```bash
python manage.py test DiseasePrediction
```

The trained models are cached in `trained_models/engine.joblib` and rebuilt automatically when the dataset or the scikit-learn version changes.

### API example

```bash
curl -X POST http://127.0.0.1:8000/api/predict/ \
  -H "Content-Type: application/json" \
  -d '{"symptoms": ["itching", "skin_rash", "nodal_skin_eruptions"], "algorithm": "RandomForest"}'
```

## Security & privacy

- Report URLs are random UUIDs. Reports saved to an account are visible only to their owner (and staff).
- CSRF protection on every form. Every symptom is validated against the model vocabulary on the server.
- The CSV export neutralises spreadsheet formulas (CSV injection).
- The JSON API is stateless: it reads no cookies or session data and writes nothing.

## Limitations

- It always predicts one of the 41 diseases in the dataset, even when the true condition is something else.
- Symptoms are yes/no only. Age and gender are recorded on the report but not used by the models.
- Look-alike diseases (e.g. the hepatitis family) cannot be reliably separated from symptoms alone.

## Tech stack

Python · Django 4.2 · scikit-learn · pandas · NumPy · joblib · SQLite · Chart.js · Lucide icons · hand-written CSS/JS (no build step; works offline except web fonts).

## Credits

Originally based on [sanu0711/Disease-Prediction-System](https://github.com/sanu0711/Disease-Prediction-System). Dataset files come from that repository.

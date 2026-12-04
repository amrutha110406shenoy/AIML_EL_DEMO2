"""ML engine: data loading, training, honest evaluation, prediction and explanation.

Models are trained once and cached in trained_models/engine.joblib.
Force a rebuild after changing data or models:  python manage.py train_models
"""
import time
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from django.utils import timezone
from django.utils.text import slugify
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'dataset'
TRAINING_CSV = DATA_DIR / 'training.csv'
ENGINE_PATH = BASE_DIR / 'trained_models' / 'engine.joblib'
SCHEMA = 1  # bump when the engine dict layout changes
SEED = 42
FOLDS = 5
KEEP_LEVELS = (1.0, 0.75, 0.5, 0.25)  # share of a patient's symptoms the model is shown

ALGORITHMS = {
    'Ensemble': {
        'label': 'Soft-Voting Ensemble', 'short': 'ENS', 'icon': 'layers',
        'blurb': 'Averages the class probabilities of all five models, so one model\'s blind spot gets outvoted.',
    },
    'RandomForest': {
        'label': 'Random Forest', 'short': 'RF', 'icon': 'trees',
        'blurb': '200 decorrelated decision trees vote. Each tree sees a random subset of symptoms, '
                 'which makes the forest tolerant of symptoms the patient forgot to mention.',
    },
    'SVM': {
        'label': 'Support Vector Machine', 'short': 'SVM', 'icon': 'split',
        'blurb': 'Finds maximum-margin boundaries between diseases in a 132-dimensional RBF kernel space; '
                 'probabilities come from Platt scaling.',
    },
    'KNN': {
        'label': 'K-Nearest Neighbors', 'short': 'KNN', 'icon': 'scan-search',
        'blurb': 'Looks up the 3 recorded patient profiles closest to yours and lets them vote.',
    },
    'NaiveBayes': {
        'label': 'Gaussian Naive Bayes', 'short': 'NB', 'icon': 'sigma',
        'blurb': 'Applies Bayes\' theorem assuming symptoms are independent given the disease. '
                 'Fast, probabilistic, surprisingly strong.',
    },
    'DecisionTree': {
        'label': 'Decision Tree', 'short': 'DT', 'icon': 'git-branch',
        'blurb': 'A single tree of yes/no symptom questions. Fully interpretable, but brittle: '
                 'one missing symptom can send it down the wrong branch.',
    },
}

URGENCY = {
    'Emergency': 'Seek emergency care now. Call your local emergency number (108 / 112 in India).',
    'High': 'See a doctor within 24 hours. Lab tests are usually needed to confirm this.',
    'Moderate': 'Book a consultation in the next few days, sooner if symptoms get worse.',
    'Low': 'Usually manageable with self-care. See a doctor if it lasts more than a week.',
}


def base_models():
    return {
        'RandomForest': RandomForestClassifier(n_estimators=200, random_state=SEED),
        'SVM': SVC(probability=True, random_state=SEED),
        'KNN': KNeighborsClassifier(n_neighbors=3),
        'NaiveBayes': GaussianNB(),
        'DecisionTree': DecisionTreeClassifier(random_state=SEED),
    }


def clean(name):
    """Source CSVs disagree on whitespace ('Diabetes ' vs 'Diabetes')."""
    return ' '.join(str(name).split())


def pretty(symptom):
    """'spotting_ urination' -> 'Spotting urination'; 'fluid_overload.1' -> 'Fluid overload'."""
    return ' '.join(symptom.replace('.1', '').replace('_', ' ').split()).capitalize()


def load_training():
    df = pd.read_csv(TRAINING_CSV)
    df['prognosis'] = df['prognosis'].map(clean)
    return df


def _probas(models, X):
    """Per-model class probabilities, plus the soft-voting ensemble (their mean)."""
    probs = {key: model.predict_proba(X) for key, model in models.items()}
    probs['Ensemble'] = np.mean(list(probs.values()), axis=0)
    return probs


def _mask(X, keep, rng):
    """Hide all but `keep` share of each row's symptoms (at least one): simulates partial reporting."""
    X = X.copy()
    for row in X:
        present = np.flatnonzero(row)
        hide = rng.choice(present, len(present) - max(1, round(len(present) * keep)), replace=False)
        row[hide] = 0
    return X


def _evaluate(raw, features):
    uniq = raw.drop_duplicates()
    X, y = uniq[features].to_numpy(), uniq['prognosis'].to_numpy()
    classes = np.unique(y)
    rng = np.random.default_rng(SEED)
    proba = {(k, keep): np.zeros((len(y), len(classes))) for k in ALGORITHMS for keep in KEEP_LEVELS}

    # Stratified k-fold on de-duplicated rows: no test profile is ever seen in training.
    for train, test in StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(X, y):
        fitted = {k: m.fit(X[train], y[train]) for k, m in base_models().items()}
        assert all((m.classes_ == classes).all() for m in fitted.values())
        for keep in KEEP_LEVELS:
            for k, p in _probas(fitted, _mask(X[test], keep, rng)).items():
                proba[k, keep][test] = p

    models = {}
    for k in ALGORITHMS:
        full = proba[k, 1.0]
        pred = classes[full.argmax(1)]
        half = classes[proba[k, 0.5].argmax(1)]
        cm = confusion_matrix(y, half, labels=classes)
        off = cm.copy()
        np.fill_diagonal(off, 0)
        worst = np.dstack(np.unravel_index(np.argsort(off, axis=None)[::-1][:6], off.shape))[0]
        models[k] = {
            'accuracy': float((pred == y).mean()),
            'precision': float(precision_score(y, pred, average='macro', zero_division=0)),
            'recall': float(recall_score(y, pred, average='macro', zero_division=0)),
            'f1': float(f1_score(y, pred, average='macro', zero_division=0)),
            'top3': float(top_k_accuracy_score(y, full, k=3, labels=classes)),
            'robustness': [
                {
                    'keep': keep,
                    'top1': float((classes[proba[k, keep].argmax(1)] == y).mean()),
                    'top3': float(top_k_accuracy_score(y, proba[k, keep], k=3, labels=classes)),
                }
                for keep in KEEP_LEVELS
            ],
            'confusion': cm.tolist(),
            'confused_pairs': [
                {'true': str(classes[i]), 'pred': str(classes[j]), 'count': int(off[i, j])}
                for i, j in worst if off[i, j] > 0
            ],
        }
        models[k]['robust_score'] = float(np.mean([r['top1'] for r in models[k]['robustness']]))

    # The trap this project avoids: a random split of the raw file puts copies of test rows in training.
    Xr, yr = raw[features].to_numpy(), raw['prognosis'].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(Xr, yr, test_size=0.2, random_state=SEED, stratify=yr)
    seen = {row.tobytes() for row in Xtr}
    leakage = {
        'naive_accuracy': float(DecisionTreeClassifier(random_state=SEED).fit(Xtr, ytr).score(Xte, yte)),
        'test_rows_in_train': float(np.mean([row.tobytes() in seen for row in Xte])),
        'honest_accuracy': models['DecisionTree']['accuracy'],
    }

    per_row = uniq[features].sum(axis=1)
    sym_freq = uniq[features].sum().sort_values(ascending=False)
    dataset = {
        'rows': len(raw),
        'unique_rows': len(uniq),
        'duplicate_share': 1 - len(uniq) / len(raw),
        'features': len(features),
        'empty_features': [f for f in features if raw[f].sum() == 0],
        'classes': len(classes),
        'sparsity': float(1 - uniq[features].to_numpy().mean()),
        'symptoms_per_record': {'mean': float(per_row.mean()), 'min': int(per_row.min()), 'max': int(per_row.max())},
        'per_record_hist': {int(n): int(c) for n, c in per_row.value_counts().sort_index().items()},
        'profiles_per_class': {str(d): int(c) for d, c in uniq['prognosis'].value_counts().items()},
        'top_symptoms': [[pretty(s), int(n)] for s, n in sym_freq.head(20).items()],
    }
    return {'models': models, 'classes': [str(c) for c in classes], 'leakage': leakage, 'dataset': dataset,
            'folds': FOLDS, 'keep_levels': list(KEEP_LEVELS)}


def build():
    """Train every model on the de-duplicated data, evaluate them, and cache the result."""
    raw = load_training()
    features = [c for c in raw.columns if c != 'prognosis']
    uniq = raw.drop_duplicates().reset_index(drop=True)
    X, y = uniq[features].to_numpy(), uniq['prognosis'].to_numpy()

    models, timing = {}, {}
    for key, model in base_models().items():
        t0 = time.perf_counter()
        model.fit(X, y)
        fit_ms = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        for _ in range(20):
            model.predict_proba(X[:1])
        timing[key] = {'fit_ms': fit_ms, 'predict_ms': (time.perf_counter() - t0) * 1000 / 20}
        models[key] = model
    timing['Ensemble'] = {f: sum(t[f] for t in timing.values()) for f in ('fit_ms', 'predict_ms')}

    metrics = _evaluate(raw, features)
    for key, t in timing.items():
        metrics['models'][key].update(t)
    rf = models['RandomForest']
    metrics['importance'] = [[pretty(features[i]), float(rf.feature_importances_[i])]
                             for i in np.argsort(rf.feature_importances_)[::-1][:15]]

    engine = {
        'schema': SCHEMA,
        'sklearn': sklearn.__version__,
        'data_mtime': TRAINING_CSV.stat().st_mtime,
        'built_at': timezone.now(),
        'features': features,
        'active': [f for f in features if uniq[f].sum() > 0],
        'models': models,
        'uniq': uniq,
        'profile': uniq.groupby('prognosis')[features].mean(),
        'metrics': metrics,
    }
    ENGINE_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(engine, ENGINE_PATH)
    return engine


@lru_cache(maxsize=1)
def engine():
    if ENGINE_PATH.exists():
        cached = joblib.load(ENGINE_PATH)
        if (cached.get('schema'), cached.get('sklearn'), cached.get('data_mtime')) == (
                SCHEMA, sklearn.__version__, TRAINING_CSV.stat().st_mtime):
            return cached
    return build()


@lru_cache(maxsize=1)
def catalog():
    """Disease name -> description, precautions, category, specialist, urgency, slug."""
    desc = pd.read_csv(DATA_DIR / 'symptom_Description.csv')
    prec = pd.read_csv(DATA_DIR / 'symptom_precaution.csv')
    meta = pd.read_csv(DATA_DIR / 'disease_meta.csv')
    descriptions = {clean(d): t for d, t in zip(desc['Disease'], desc['Description'])}
    # The description file spells this label differently from the training file.
    descriptions.setdefault('Dimorphic hemmorhoids(piles)', descriptions.get('Dimorphic hemorrhoids(piles)', ''))
    precautions = {clean(r[0]): [p.strip().capitalize() for p in r[1:] if isinstance(p, str)]
                   for r in prec.itertuples(index=False)}
    out = {}
    for r in meta.itertuples(index=False):
        name = clean(r.Disease)
        out[name] = {
            'name': name, 'slug': slugify(name), 'description': descriptions.get(name, ''),
            'precautions': precautions.get(name, []), 'category': r.Category,
            'specialist': r.Specialist, 'urgency': r.Urgency, 'advice': URGENCY[r.Urgency],
        }
    return out


def symptom_choices():
    """(key, label) for every symptom that occurs in the data, sorted by label."""
    return sorted(((s, pretty(s)) for s in engine()['active']), key=lambda c: c[1])


def valid_symptoms():
    return set(engine()['active'])


def recommended():
    """The model that holds up best when patients report only some of their symptoms."""
    models = engine()['metrics']['models']
    return max(models, key=lambda k: models[k]['robust_score'])


def predict(symptoms, algorithm='Ensemble'):
    e = engine()
    chosen = set(symptoms)
    x = np.array([[int(f in chosen) for f in e['features']]])
    probs = _probas(e['models'], x)
    classes = e['models']['RandomForest'].classes_
    p = probs[algorithm][0]
    differential = [{'disease': str(classes[i]), 'probability': float(p[i])} for i in p.argsort()[::-1][:5]]
    disease = differential[0]['disease']
    votes = [
        {'key': k, 'label': ALGORITHMS[k]['label'], 'short': ALGORITHMS[k]['short'],
         'disease': str(classes[q[0].argmax()]), 'probability': float(q[0].max())}
        for k, q in probs.items() if k != 'Ensemble'
    ]
    return {
        'disease': disease,
        'confidence': differential[0]['probability'],
        'algorithm': algorithm,
        'differential': differential,
        'votes': votes,
        'agreement': sum(v['disease'] == disease for v in votes),
        **explain(disease, list(symptoms)),
    }


def explain(disease, symptoms):
    """Which reported symptoms fit the predicted disease, which don't, and what else to check."""
    profile = engine()['profile'].loc[disease]
    matched = sorted((s for s in symptoms if profile[s] > 0), key=lambda s: -profile[s])
    typical = profile[profile >= 0.5].drop(symptoms, errors='ignore').sort_values(ascending=False).head(6)
    return {
        'matched': [{'key': s, 'name': pretty(s), 'share': float(profile[s])} for s in matched],
        'unexplained': [{'key': s, 'name': pretty(s)} for s in symptoms if profile[s] == 0],
        'also_check': [{'key': s, 'name': pretty(s), 'share': float(v)} for s, v in typical.items()],
        'coverage': len(matched) / len(symptoms),
    }


def suggest(symptoms, limit=8):
    """Symptoms that co-occur with the selection, and how many diseases still fit all of it."""
    e = engine()
    uniq, symptoms = e['uniq'], list(symptoms)
    rows = uniq[uniq[symptoms].all(axis=1)] if symptoms else uniq
    freq = rows[e['active']].sum().drop(symptoms).sort_values(ascending=False)
    freq = freq[freq > 0].head(limit)
    return {
        'remaining': int(rows['prognosis'].nunique()),
        'total': len(e['profile']),
        'candidates': sorted(rows['prognosis'].unique().tolist())[:6],
        'suggestions': [{'key': s, 'name': pretty(s)} for s in freq.index],
    }


def disease_profile(disease):
    """Symptoms recorded for a disease, with the share of its profiles that include each."""
    profile = engine()['profile'].loc[disease]
    profile = profile[profile > 0].sort_values(ascending=False)
    return [{'key': s, 'name': pretty(s), 'share': float(v)} for s, v in profile.items()]


def similar(disease, limit=4):
    """Diseases with the most overlapping symptom sets (Jaccard similarity)."""
    present = engine()['profile'] > 0
    target = present.loc[disease]
    jaccard = ((present & target).sum(axis=1) / (present | target).sum(axis=1)).drop(disease)
    return [(str(d), float(s)) for d, s in jaccard.sort_values(ascending=False).head(limit).items() if s > 0]

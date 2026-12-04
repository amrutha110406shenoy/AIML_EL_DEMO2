import csv
import json
from collections import Counter

from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth.forms import UserCreationForm
from django.db.models import Avg
from django.http import Http404, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST

from . import ml
from .forms import PredictForm
from .models import SESSION_KEY, Prediction

URGENCY_ORDER = ['Emergency', 'High', 'Moderate', 'Low']


def _visible(request):
    """Reports the visitor owns: their account's, or this browser session's anonymous ones."""
    if request.user.is_authenticated:
        return Prediction.objects.filter(user=request.user)
    return Prediction.objects.filter(user=None, pk__in=request.session.get(SESSION_KEY, []))


def home(request):
    metrics = ml.engine()['metrics']
    best = ml.recommended()
    return render(request, 'home.html', {
        'dataset': metrics['dataset'],
        'leakage': metrics['leakage'],
        'best': ml.ALGORITHMS[best],
        'best_metrics': metrics['models'][best],
        'report_count': Prediction.objects.count(),
    })


def predict(request):
    best = ml.recommended()
    form = PredictForm(request.POST or None, initial={'algorithm': best, 'symptoms': request.GET.getlist('s')})
    if form.is_valid():
        data = form.cleaned_data
        result = ml.predict(data['symptoms'], data['algorithm'])
        report = Prediction.objects.create(
            user=request.user if request.user.is_authenticated else None,
            patient_name=data['patient_name'], age=data['age'], gender=data['gender'],
            symptoms=data['symptoms'], algorithm=data['algorithm'],
            disease=result['disease'], confidence=result['confidence'], details=result,
        )
        if not report.user:
            request.session[SESSION_KEY] = [str(report.pk)] + request.session.get(SESSION_KEY, [])[:99]
        return redirect('result', pk=report.pk)
    return render(request, 'predict.html', {
        'form': form,
        'symptoms': ml.symptom_choices(),
        'selected': form['symptoms'].value() or [],
        'algorithms': ml.ALGORITHMS,
        'best': best,
        'chosen_algorithm': form['algorithm'].value() or best,
    })


def result(request, pk):
    report = get_object_or_404(Prediction, pk=pk)
    if report.user_id and report.user_id != request.user.id and not request.user.is_staff:
        raise Http404
    catalog = ml.catalog()
    d = report.details
    for item in d['differential']:
        item['info'] = catalog[item['disease']]
    return render(request, 'result.html', {
        'report': report,
        'd': d,
        'info': catalog[report.disease],
        'algo': ml.ALGORITHMS[report.algorithm],
        'symptom_names': [ml.pretty(s) for s in report.symptoms],
        'can_delete': _visible(request).filter(pk=pk).exists(),
    })


@require_POST
def delete_prediction(request, pk):
    get_object_or_404(_visible(request), pk=pk).delete()
    messages.success(request, 'Report deleted.')
    return redirect('history')


def history(request):
    catalog = ml.catalog()
    reports = list(_visible(request))
    for r in reports:
        r.info = catalog[r.disease]
    urgency = Counter(r.info['urgency'] for r in reports)
    top = Counter(r.disease for r in reports).most_common(6)
    return render(request, 'history.html', {
        'reports': reports,
        'avg_confidence': _visible(request).aggregate(v=Avg('confidence'))['v'],
        'distinct': len({r.disease for r in reports}),
        'urgent': urgency['Emergency'] + urgency['High'],
        'urgency': [(u, urgency[u]) for u in URGENCY_ORDER if urgency[u]],
        'top': [(name, n, catalog[name]) for name, n in top],
        'top_max': top[0][1] if top else 1,
    })


def _csv_safe(value):
    """Stop spreadsheet apps from running user text as a formula (CSV injection)."""
    value = str(value)
    return "'" + value if value[:1] in ('=', '+', '-', '@', '\t', '\r') else value


def history_csv(request):
    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = 'attachment; filename="symptoscope-history.csv"'
    writer = csv.writer(response)
    writer.writerow(['date', 'patient', 'age', 'gender', 'symptoms', 'model', 'prediction', 'confidence'])
    for r in _visible(request):
        writer.writerow([r.created_at.isoformat(timespec='minutes'), _csv_safe(r.patient_name), r.age or '',
                         r.get_gender_display(), '; '.join(ml.pretty(s) for s in r.symptoms),
                         ml.ALGORITHMS[r.algorithm]['label'], r.disease, f'{r.confidence:.3f}'])
    return response


def model_lab(request):
    metrics = ml.engine()['metrics']
    best = ml.recommended()
    rows = [dict(key=k, **ml.ALGORITHMS[k], **metrics['models'][k]) for k in ml.ALGORITHMS]
    for row in rows:
        row['half'], row['quarter'] = row['robustness'][2], row['robustness'][3]
    chart = {
        'keep_levels': metrics['keep_levels'],
        'series': [{'key': r['key'], 'label': r['label'], 'short': r['short'],
                    'top1': [x['top1'] for x in r['robustness']],
                    'top3': [x['top3'] for x in r['robustness']]} for r in rows],
        'importance': metrics['importance'],
        'classes': metrics['classes'],
        'confusion': {k: metrics['models'][k]['confusion'] for k in ml.ALGORITHMS},
    }
    return render(request, 'model_lab.html', {
        'rows': rows, 'best': best, 'best_row': next(r for r in rows if r['key'] == best),
        'leakage': metrics['leakage'], 'dataset': metrics['dataset'], 'folds': metrics['folds'],
        'chart': chart, 'algorithms': ml.ALGORITHMS, 'built_at': ml.engine()['built_at'],
    })


def data_explorer(request):
    e = ml.engine()
    ds = e['metrics']['dataset']
    catalog = ml.catalog()
    categories = Counter(info['category'] for info in catalog.values()).most_common()
    lookup = {s: sorted(([d, round(float(v), 3)] for d, v in e['profile'][s].items() if v > 0), key=lambda x: -x[1])
              for s in e['active']}
    return render(request, 'data_explorer.html', {
        'ds': ds,
        'categories': categories,
        'category_max': categories[0][1],
        'symptoms': ml.symptom_choices(),
        'chart': {
            'hist': ds['per_record_hist'],
            'top_symptoms': ds['top_symptoms'],
            'profiles': sorted(ds['profiles_per_class'].items(), key=lambda x: -x[1]),
            'lookup': lookup,
            'slugs': {name: info['slug'] for name, info in catalog.items()},
        },
    })


def diseases(request):
    profile = ml.engine()['profile']
    items = sorted(ml.catalog().values(), key=lambda i: i['name'].lower().lstrip('('))
    for item in items:
        item['symptom_count'] = int((profile.loc[item['name']] > 0).sum())
    return render(request, 'diseases.html', {
        'items': items,
        'categories': sorted({i['category'] for i in items}),
    })


def disease_detail(request, slug):
    catalog = ml.catalog()
    info = next((i for i in catalog.values() if i['slug'] == slug), None)
    if info is None:
        raise Http404
    profile = ml.disease_profile(info['name'])
    return render(request, 'disease_detail.html', {
        'info': info,
        'profile': profile,
        'similar': [(catalog[name], score) for name, score in ml.similar(info['name'])],
        'check_keys': [p['key'] for p in profile if p['share'] >= 0.5][:6],
    })


def about(request):
    metrics = ml.engine()['metrics']
    return render(request, 'about.html', {
        'algos': [(k, a, metrics['models'][k]) for k, a in ml.ALGORITHMS.items()],
        'dataset': metrics['dataset'],
    })


def signup(request):
    form = UserCreationForm(request.POST or None)
    if form.is_valid():
        login(request, form.save())
        messages.success(request, 'Account created. Your reports are now saved to it.')
        return redirect('history')
    return render(request, 'registration/signup.html', {'form': form})


# ---- JSON API ---------------------------------------------------------------

@require_GET
def api_symptoms(request):
    return JsonResponse({'symptoms': [{'key': k, 'name': n} for k, n in ml.symptom_choices()]})


@require_GET
def api_suggest(request):
    valid = ml.valid_symptoms()
    return JsonResponse(ml.suggest([s for s in request.GET.getlist('s') if s in valid]))


@csrf_exempt  # stateless: reads no cookies or session, writes nothing
@require_POST
def api_predict(request):
    try:
        body = json.loads(request.body)
    except ValueError:
        return JsonResponse({'error': 'Body must be JSON.'}, status=400)
    if not isinstance(body, dict):
        return JsonResponse({'error': 'Body must be a JSON object.'}, status=400)
    symptoms, algorithm = body.get('symptoms'), body.get('algorithm', ml.recommended())
    if not isinstance(symptoms, list) or not symptoms:
        return JsonResponse({'error': '"symptoms" must be a non-empty list. See /api/symptoms/.'}, status=400)
    valid = ml.valid_symptoms()
    unknown = [s for s in symptoms if not isinstance(s, str) or s not in valid]
    if unknown:
        return JsonResponse({'error': 'Unknown symptoms.', 'unknown': unknown[:20]}, status=400)
    if not isinstance(algorithm, str) or algorithm not in ml.ALGORITHMS:
        return JsonResponse({'error': f'"algorithm" must be one of {list(ml.ALGORITHMS)}.'}, status=400)
    return JsonResponse(ml.predict(list(dict.fromkeys(symptoms)), algorithm))

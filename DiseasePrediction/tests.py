import json

from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse

from . import ml
from .models import Prediction
from .views import _csv_safe

FUNGAL = ['itching', 'skin_rash', 'nodal_skin_eruptions', 'dischromic _patches']


class EngineTests(TestCase):
    def test_every_class_has_catalog_entry(self):
        catalog = ml.catalog()
        for disease in ml.engine()['metrics']['classes']:
            self.assertIn(disease, catalog)
            self.assertTrue(catalog[disease]['description'], disease)

    def test_predicts_textbook_case_with_every_model(self):
        for algorithm in ml.ALGORITHMS:
            self.assertEqual(ml.predict(FUNGAL, algorithm)['disease'], 'Fungal infection', algorithm)

    def test_result_shape(self):
        r = ml.predict(FUNGAL)
        self.assertEqual(len(r['differential']), 5)
        self.assertAlmostEqual(sum(1 for _ in r['votes']), 5)
        self.assertEqual(r['coverage'], 1.0)
        self.assertEqual(r['unexplained'], [])

    def test_evaluation_detects_leakage_and_dedupes(self):
        m = ml.engine()['metrics']
        self.assertEqual(m['dataset']['unique_rows'], 304)
        self.assertGreater(m['leakage']['test_rows_in_train'], 0.95)
        for model in m['models'].values():  # accuracy can only fall as symptoms are hidden
            top1 = [r['top1'] for r in model['robustness']]
            self.assertEqual(top1, sorted(top1, reverse=True))

    def test_suggest_narrows(self):
        self.assertEqual(ml.suggest([])['remaining'], 41)
        self.assertLess(ml.suggest(['high_fever', 'headache'])['remaining'], 41)

    def test_mask_keeps_at_least_one_symptom(self):
        import numpy as np
        X = np.eye(5, dtype=int)
        masked = ml._mask(X, 0.25, np.random.default_rng(0))
        self.assertTrue((masked.sum(axis=1) == 1).all())


class PageTests(TestCase):
    def test_all_pages_render(self):
        for name in ['home', 'predict', 'history', 'model_lab', 'data_explorer', 'diseases', 'about', 'login', 'signup']:
            self.assertEqual(self.client.get(reverse(name)).status_code, 200, name)
        self.assertEqual(self.client.get(reverse('disease_detail', args=['malaria'])).status_code, 200)
        self.assertEqual(self.client.get(reverse('disease_detail', args=['nope'])).status_code, 404)

    def _predict(self, **extra):
        data = {'patient_name': 'Test', 'age': 30, 'gender': 'F', 'symptoms': FUNGAL, 'algorithm': 'Ensemble', **extra}
        return self.client.post(reverse('predict'), data)

    def test_predict_saves_and_shows_report(self):
        res = self._predict()
        report = Prediction.objects.get()
        self.assertRedirects(res, reverse('result', args=[report.pk]))
        page = self.client.get(res.url)
        self.assertContains(page, 'Fungal infection')
        self.assertContains(self.client.get(reverse('history')), 'Fungal infection')

    def test_predict_rejects_bad_input(self):
        self.assertEqual(self._predict(symptoms=['not_a_symptom']).status_code, 200)
        self.assertEqual(self._predict(symptoms=[]).status_code, 200)
        self.assertEqual(self._predict(algorithm='Magic').status_code, 200)
        self.assertFalse(Prediction.objects.exists())

    def test_owner_only_access_and_delete(self):
        owner = User.objects.create_user('owner', password='pw-12345-xyz')
        self.client.force_login(owner)
        self._predict()
        report = Prediction.objects.get()
        self.assertEqual(report.user, owner)
        self.client.logout()
        self.assertEqual(self.client.get(reverse('result', args=[report.pk])).status_code, 404)
        self.client.post(reverse('delete_prediction', args=[report.pk]))
        self.assertTrue(Prediction.objects.exists())  # a stranger can't delete it
        self.client.force_login(owner)
        self.client.post(reverse('delete_prediction', args=[report.pk]))
        self.assertFalse(Prediction.objects.exists())

    def test_guest_reports_move_into_account_on_login(self):
        self._predict()
        User.objects.create_user('late', password='pw-12345-xyz')
        self.client.post(reverse('login'), {'username': 'late', 'password': 'pw-12345-xyz'})
        self.assertEqual(Prediction.objects.get().user.username, 'late')

    def test_csv_export_neutralises_formulas(self):
        self._predict(patient_name='=HYPERLINK("x")')
        body = self.client.get(reverse('history_csv')).content.decode()
        self.assertIn("'=HYPERLINK", body)
        self.assertEqual(_csv_safe('Asha'), 'Asha')


class ApiTests(TestCase):
    def post(self, body):
        return self.client.post(reverse('api_predict'), body, content_type='application/json')

    def test_predict(self):
        res = self.post(json.dumps({'symptoms': FUNGAL, 'algorithm': 'RandomForest'}))
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()['disease'], 'Fungal infection')

    def test_validation(self):
        self.assertEqual(self.post('nope').status_code, 400)
        self.assertEqual(self.post('[]').status_code, 400)
        self.assertEqual(self.post(json.dumps({'symptoms': []})).status_code, 400)
        self.assertEqual(self.post(json.dumps({'symptoms': ['x', {'a': 1}]})).status_code, 400)
        self.assertEqual(self.post(json.dumps({'symptoms': FUNGAL, 'algorithm': ['x']})).status_code, 400)

    def test_suggest_and_symptoms(self):
        self.assertEqual(self.client.get(reverse('api_suggest'), {'s': ['high_fever', 'bogus']}).status_code, 200)
        self.assertEqual(len(self.client.get(reverse('api_symptoms')).json()['symptoms']), 131)

from django import forms

from . import ml
from .models import Prediction


class PredictForm(forms.Form):
    patient_name = forms.CharField(max_length=100)
    age = forms.IntegerField(min_value=0, max_value=120, required=False)
    gender = forms.ChoiceField(choices=[('', 'Prefer not to say')] + Prediction.GENDERS, required=False)
    symptoms = forms.MultipleChoiceField(error_messages={'required': 'Pick at least one symptom.'})
    algorithm = forms.ChoiceField(choices=[(k, v['label']) for k, v in ml.ALGORITHMS.items()])

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields['symptoms'].choices = ml.symptom_choices()

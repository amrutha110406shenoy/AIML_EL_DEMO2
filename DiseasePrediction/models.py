import uuid

from django.conf import settings
from django.contrib.auth.signals import user_logged_in
from django.db import models
from django.dispatch import receiver

SESSION_KEY = 'my_reports'  # ids of reports this browser made while logged out


class Prediction(models.Model):
    GENDERS = [('F', 'Female'), ('M', 'Male'), ('O', 'Other')]

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)  # unguessable report links
    user = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True,
                             on_delete=models.CASCADE, related_name='predictions')
    patient_name = models.CharField(max_length=100)
    age = models.PositiveSmallIntegerField(null=True, blank=True)
    gender = models.CharField(max_length=1, choices=GENDERS, blank=True)
    symptoms = models.JSONField()
    algorithm = models.CharField(max_length=20)
    disease = models.CharField(max_length=100)
    confidence = models.FloatField()
    details = models.JSONField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f'{self.patient_name}: {self.disease}'


@receiver(user_logged_in)
def claim_session_reports(sender, request, user, **kwargs):
    """Reports made before logging in move into the account."""
    Prediction.objects.filter(user=None, pk__in=request.session.get(SESSION_KEY, [])).update(user=user)
    request.session.pop(SESSION_KEY, None)

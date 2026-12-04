from django.contrib import admin

from .models import Prediction


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ('patient_name', 'disease', 'confidence', 'algorithm', 'user', 'created_at')
    list_filter = ('algorithm', 'disease', 'created_at')
    search_fields = ('patient_name', 'disease')
    readonly_fields = ('id', 'created_at')

from django.contrib import admin
from django.contrib.auth import views as auth_views
from django.urls import path

from DiseasePrediction import views

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', views.home, name='home'),
    path('predict/', views.predict, name='predict'),
    path('report/<uuid:pk>/', views.result, name='result'),
    path('report/<uuid:pk>/delete/', views.delete_prediction, name='delete_prediction'),
    path('history/', views.history, name='history'),
    path('history/export.csv', views.history_csv, name='history_csv'),
    path('model-lab/', views.model_lab, name='model_lab'),
    path('data/', views.data_explorer, name='data_explorer'),
    path('diseases/', views.diseases, name='diseases'),
    path('diseases/<slug:slug>/', views.disease_detail, name='disease_detail'),
    path('about/', views.about, name='about'),
    path('accounts/login/', auth_views.LoginView.as_view(), name='login'),
    path('accounts/logout/', auth_views.LogoutView.as_view(), name='logout'),
    path('accounts/signup/', views.signup, name='signup'),
    path('api/symptoms/', views.api_symptoms, name='api_symptoms'),
    path('api/suggest/', views.api_suggest, name='api_suggest'),
    path('api/predict/', views.api_predict, name='api_predict'),
]

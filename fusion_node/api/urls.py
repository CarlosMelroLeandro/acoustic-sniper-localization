from django.urls import path
from . import views

urlpatterns = [
    path('sensors/',          views.SensorView.as_view()),
    path('events/',           views.EventView.as_view()),
    path('localize/',         views.LocalizeView.as_view()),
    path('result/<shot_id>/', views.ResultView.as_view()),
    path('shots/',            views.ShotListView.as_view()),
]

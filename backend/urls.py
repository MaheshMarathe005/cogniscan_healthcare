from django.urls import path

from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("test/", views.test, name="test"),
    path("result/", views.result, name="result"),
    path("api/history/", views.history_api, name="history_api"),
    path("sw.js", views.service_worker, name="service_worker"),
]

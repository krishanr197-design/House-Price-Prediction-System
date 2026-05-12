from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('predict/', views.predict, name='predict'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('delete/<int:id>/', views.delete_prediction, name='delete_prediction'),
    path('analytics/', views.analytics, name='analytics'),
    path('model-comparison/', views.model_comparison, name='model_comparison'),
    path('export/', views.export_predictions, name='export_predictions'),
    path('image-prediction/', views.image_prediction, name='image_prediction'),
    path('api/predict-image/', views.api_predict_image, name='api_predict_image'),
    path('neighborhood-comparison/', views.neighborhood_comparison, name='neighborhood_comparison'),
    path('price-recommendations/', views.price_recommendations, name='price_recommendations'),
]
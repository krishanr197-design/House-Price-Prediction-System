from django.urls import path
from . import api_views

urlpatterns = [
    # Prediction APIs
    path('predict/', api_views.predict_price_api, name='predict_price_api'),
    path('predictions/', api_views.get_predictions_api, name='get_predictions_api'),
    path('predict-image/', api_views.predict_with_image_api, name='predict_with_image_api'),
    path('compare/', api_views.model_comparison_api, name='model_comparison_api'),
    path('delete/<int:pk>/', api_views.delete_prediction_api, name='delete_prediction_api'),
]

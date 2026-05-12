from rest_framework import serializers
from .models import Prediction

class PredictionSerializer(serializers.ModelSerializer):
    class Meta:
        model = Prediction
        fields = '__all__'
        read_only_fields = ['user', 'predicted_price', 'created_at']

class PredictionInputSerializer(serializers.Serializer):
    area = serializers.FloatField(min_value=100, max_value=10000)
    bedrooms = serializers.IntegerField(min_value=1, max_value=10)
    bathrooms = serializers.IntegerField(min_value=1, max_value=10)
    floors = serializers.IntegerField(min_value=1, max_value=5)
    parking = serializers.BooleanField()
    age = serializers.IntegerField(min_value=0, max_value=100)
    location = serializers.IntegerField(min_value=0, max_value=2)
    model = serializers.ChoiceField(choices=[
        ('lr', 'Linear Regression'),
        ('rf', 'Random Forest'),
        ('gb', 'Gradient Boosting'),
        ('xgb', 'XGBoost'),
        ('svm', 'SVM'),
        ('nn', 'Neural Network')
    ])

class PropertyImageSerializer(serializers.Serializer):
    image = serializers.ImageField()
    area = serializers.FloatField(min_value=100, max_value=10000)
    bedrooms = serializers.IntegerField(min_value=1, max_value=10)
    bathrooms = serializers.IntegerField(min_value=1, max_value=10)
    floors = serializers.IntegerField(min_value=1, max_value=5)
    parking = serializers.BooleanField()
    age = serializers.IntegerField(min_value=0, max_value=100)
    location = serializers.IntegerField(min_value=0, max_value=2)

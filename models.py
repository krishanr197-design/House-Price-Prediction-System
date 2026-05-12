from django.db import models
from django.contrib.auth.models import User

class Neighborhood(models.Model):
    LOCATION_TYPES = [
        (0, 'Rural'),
        (1, 'Suburban'),
        (2, 'Urban'),
    ]
    
    name = models.CharField(max_length=100)
    location_type = models.IntegerField(choices=LOCATION_TYPES)
    avg_price_per_sqft = models.FloatField()
    school_rating = models.FloatField(default=3.0)  # 1-5 rating
    crime_rate = models.FloatField(default=5.0)  # 1-10 (lower is better)
    amenities_score = models.FloatField(default=5.0)  # 1-10
    transport_score = models.FloatField(default=5.0)  # 1-10
    description = models.TextField(blank=True)
    
    def __str__(self):
        return f"{self.name} ({self.get_location_type_display()})"
    
    class Meta:
        ordering = ['location_type', 'name']

class Prediction(models.Model):
    MODEL_CHOICES = [
        ('lr', 'Linear Regression'),
        ('rf', 'Random Forest'),
        ('gb', 'Gradient Boosting'),
        ('xgb', 'XGBoost'),
        ('svm', 'SVM'),
        ('nn', 'Neural Network'),
    ]

    user = models.ForeignKey(User, on_delete=models.CASCADE)
    area = models.FloatField()
    bedrooms = models.IntegerField()
    bathrooms = models.IntegerField()
    floors = models.IntegerField()
    parking = models.BooleanField()   # True/False
    age = models.IntegerField()
    location = models.IntegerField()  # 0=rural, 1=suburban, 2=urban

    predicted_price = models.FloatField()
    model_used = models.CharField(max_length=10, choices=MODEL_CHOICES)

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.user.username} - ₹{self.predicted_price}"

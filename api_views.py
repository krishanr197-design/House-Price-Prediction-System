from rest_framework import status, permissions
from rest_framework.decorators import api_view, permission_classes
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework.parsers import MultiPartParser, FormParser
from django.contrib.auth.models import User
from django.shortcuts import get_object_or_404
import pickle
import os
import numpy as np
import cv2
from PIL import Image
import io
import base64

from .models import Prediction
from .serializers import PredictionSerializer, PredictionInputSerializer, PropertyImageSerializer

# Load models
BASE_DIR = os.path.dirname(__file__)

lr_model = pickle.load(open(os.path.join(BASE_DIR, 'ml_model/lr_model.pkl'), 'rb'))
rf_model = pickle.load(open(os.path.join(BASE_DIR, 'ml_model/rf_model.pkl'), 'rb'))
gb_model = pickle.load(open(os.path.join(BASE_DIR, 'ml_model/gb_model.pkl'), 'rb'))
xgb_model = pickle.load(open(os.path.join(BASE_DIR, 'ml_model/xgb_model.pkl'), 'rb'))
svm_model = pickle.load(open(os.path.join(BASE_DIR, 'ml_model/svm_model.pkl'), 'rb'))
scaler = pickle.load(open(os.path.join(BASE_DIR, 'ml_model/scaler.pkl'), 'rb'))

@api_view(['POST'])
@permission_classes([permissions.IsAuthenticated])
def predict_price_api(request):
    """
    Real-time price prediction API endpoint
    """
    try:
        serializer = PredictionInputSerializer(data=request.data)
        if serializer.is_valid():
            data = serializer.validated_data
            
            # Prepare features
            features = [[data['area'], data['bedrooms'], data['bathrooms'], 
                        data['floors'], int(data['parking']), data['age'], data['location']]]
            
            # Select model
            model_choice = data['model']
            if model_choice == 'lr':
                predicted_price = lr_model.predict(features)[0]
                model_name = "Linear Regression"
            elif model_choice == 'rf':
                predicted_price = rf_model.predict(features)[0]
                model_name = "Random Forest"
            elif model_choice == 'gb':
                predicted_price = gb_model.predict(features)[0]
                model_name = "Gradient Boosting"
            elif model_choice == 'xgb':
                predicted_price = xgb_model.predict(features)[0]
                model_name = "XGBoost"
            elif model_choice == 'svm':
                features_scaled = scaler.transform(features)
                predicted_price = svm_model.predict(features_scaled)[0]
                model_name = "SVM"
            else:
                predicted_price = rf_model.predict(features)[0]
                model_name = "Random Forest"
            
            # Save prediction
            prediction = Prediction.objects.create(
                user=request.user,
                area=data['area'],
                bedrooms=data['bedrooms'],
                bathrooms=data['bathrooms'],
                floors=data['floors'],
                parking=data['parking'],
                age=data['age'],
                location=data['location'],
                predicted_price=predicted_price,
                model_used=model_choice
            )
            
            # Return response
            response_data = {
                'success': True,
                'predicted_price': round(float(predicted_price), 2),
                'model_used': model_name,
                'prediction_id': prediction.id,
                'input_data': data
            }
            
            return Response(response_data, status=status.HTTP_201_CREATED)
        
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)
    
    except Exception as e:
        return Response({
            'success': False,
            'error': str(e)
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

@api_view(['GET'])
@permission_classes([permissions.IsAuthenticated])
def get_predictions_api(request):
    """
    Get user's prediction history API
    """
    try:
        predictions = Prediction.objects.filter(user=request.user).order_by('-created_at')
        serializer = PredictionSerializer(predictions, many=True)
        
        return Response({
            'success': True,
            'predictions': serializer.data,
            'total_count': predictions.count()
        })
    
    except Exception as e:
        return Response({
            'success': False,
            'error': str(e)
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

@api_view(['POST'])
@permission_classes([permissions.IsAuthenticated])
def predict_with_image_api(request):
    """
    Property image upload and analysis API
    """
    try:
        serializer = PropertyImageSerializer(data=request.data)
        if serializer.is_valid():
            data = serializer.validated_data
            image_file = data['image']
            
            # Process image
            image = Image.open(image_file)
            image_array = np.array(image)
            
            # Basic image analysis
            image_features = analyze_property_image(image_array)
            
            # Prepare features with image analysis
            base_features = [data['area'], data['bedrooms'], data['bathrooms'], 
                           data['floors'], int(data['parking']), data['age'], data['location']]
            
            # Combine with image features (simplified for demo)
            combined_features = base_features + list(image_features.values())
            
            # Use Random Forest for image-based prediction
            features_reshaped = np.array(combined_features[:7]).reshape(1, -1)
            predicted_price = rf_model.predict(features_reshaped)[0]
            
            # Adjust price based on image analysis
            image_quality_score = image_features.get('quality_score', 0.5)
            price_adjustment = 1.0 + (image_quality_score - 0.5) * 0.2  # ±10% adjustment
            adjusted_price = predicted_price * price_adjustment
            
            response_data = {
                'success': True,
                'predicted_price': round(float(adjusted_price), 2),
                'original_price': round(float(predicted_price), 2),
                'price_adjustment': round(float(price_adjustment), 3),
                'image_analysis': image_features,
                'input_data': {
                    'area': data['area'],
                    'bedrooms': data['bedrooms'],
                    'bathrooms': data['bathrooms'],
                    'floors': data['floors'],
                    'parking': data['parking'],
                    'age': data['age'],
                    'location': data['location']
                }
            }
            
            return Response(response_data, status=status.HTTP_201_CREATED)
        
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)
    
    except Exception as e:
        return Response({
            'success': False,
            'error': str(e)
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

def analyze_property_image(image_array):
    """
    Basic property image analysis
    """
    try:
        # Convert to grayscale for analysis
        if len(image_array.shape) == 3:
            gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_array
        
        # Basic metrics
        height, width = gray.shape
        aspect_ratio = width / height
        
        # Calculate brightness (average pixel value)
        brightness = np.mean(gray) / 255.0
        
        # Calculate contrast (standard deviation)
        contrast = np.std(gray) / 255.0
        
        # Edge detection (as a measure of detail/complexity)
        edges = cv2.Canny(gray, 100, 200)
        edge_density = np.sum(edges > 0) / (height * width)
        
        # Simple quality score (combination of factors)
        quality_score = min(1.0, max(0.0, 
            0.3 * (1.0 - abs(brightness - 0.5)) +  # Good brightness
            0.3 * contrast +                       # Good contrast
            0.4 * min(1.0, edge_density * 100)     # Good detail
        ))
        
        return {
            'width': width,
            'height': height,
            'aspect_ratio': round(aspect_ratio, 3),
            'brightness': round(brightness, 3),
            'contrast': round(contrast, 3),
            'edge_density': round(edge_density, 6),
            'quality_score': round(quality_score, 3)
        }
    
    except Exception as e:
        return {
            'error': str(e),
            'quality_score': 0.5  # Default score
        }

@api_view(['GET'])
@permission_classes([permissions.IsAuthenticated])
def model_comparison_api(request):
    """
    Compare all models for given input parameters
    """
    try:
        # Get query parameters
        area = float(request.GET.get('area', 2000))
        bedrooms = int(request.GET.get('bedrooms', 3))
        bathrooms = int(request.GET.get('bathrooms', 2))
        floors = int(request.GET.get('floors', 2))
        parking = int(request.GET.get('parking', 1))
        age = int(request.GET.get('age', 5))
        location = int(request.GET.get('location', 1))
        
        # Prepare features
        features = [[area, bedrooms, bathrooms, floors, parking, age, location]]
        features_scaled = scaler.transform(features)
        
        # Get predictions from all models
        predictions = {
            'Linear Regression': float(lr_model.predict(features)[0]),
            'Random Forest': float(rf_model.predict(features)[0]),
            'Gradient Boosting': float(gb_model.predict(features)[0]),
            'XGBoost': float(xgb_model.predict(features)[0]),
            'SVM': float(svm_model.predict(features_scaled)[0]),
        }
        
        # Calculate statistics
        prices = list(predictions.values())
        avg_price = np.mean(prices)
        min_price = np.min(prices)
        max_price = np.max(prices)
        std_price = np.std(prices)
        
        response_data = {
            'success': True,
            'predictions': {k: round(v, 2) for k, v in predictions.items()},
            'statistics': {
                'average_price': round(float(avg_price), 2),
                'min_price': round(float(min_price), 2),
                'max_price': round(float(max_price), 2),
                'std_deviation': round(float(std_price), 2)
            },
            'input_parameters': {
                'area': area,
                'bedrooms': bedrooms,
                'bathrooms': bathrooms,
                'floors': floors,
                'parking': bool(parking),
                'age': age,
                'location': location
            }
        }
        
        return Response(response_data)
    
    except Exception as e:
        return Response({
            'success': False,
            'error': str(e)
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

@api_view(['DELETE'])
@permission_classes([permissions.IsAuthenticated])
def delete_prediction_api(request, pk):
    """
    Delete a specific prediction
    """
    try:
        prediction = get_object_or_404(Prediction, pk=pk, user=request.user)
        prediction.delete()
        
        return Response({
            'success': True,
            'message': 'Prediction deleted successfully'
        })
    
    except Exception as e:
        return Response({
            'success': False,
            'error': str(e)
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

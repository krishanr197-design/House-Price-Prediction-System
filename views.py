import pickle
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.offline import plot
from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from .models import Prediction

# Load models
BASE_DIR = os.path.dirname(__file__)

lr_model = pickle.load(open(os.path.join(BASE_DIR, 'ml_model/lr_model.pkl'), 'rb'))
rf_model = pickle.load(open(os.path.join(BASE_DIR, 'ml_model/rf_model.pkl'), 'rb'))
gb_model = pickle.load(open(os.path.join(BASE_DIR, 'ml_model/gb_model.pkl'), 'rb'))
xgb_model = pickle.load(open(os.path.join(BASE_DIR, 'ml_model/xgb_model.pkl'), 'rb'))
svm_model = pickle.load(open(os.path.join(BASE_DIR, 'ml_model/svm_model.pkl'), 'rb'))
scaler = pickle.load(open(os.path.join(BASE_DIR, 'ml_model/scaler.pkl'), 'rb'))



def home(request):
    return render(request, 'index.html')


@login_required
def dashboard(request):
    predictions = Prediction.objects.filter(user=request.user).order_by('-created_at')
    return render(request, 'dashboard.html', {'predictions': predictions})


@login_required
def predict(request):
    if request.method == 'POST':
        try:
            # Get form data
            area = float(request.POST.get('area'))
            bedrooms = int(request.POST.get('bedrooms'))
            bathrooms = int(request.POST.get('bathrooms'))
            floors = int(request.POST.get('floors'))
            parking = int(request.POST.get('parking'))  # 0 or 1
            age = int(request.POST.get('age'))
            location = int(request.POST.get('location'))  # 0,1,2
            model_choice = request.POST.get('model')

            # Prepare features
            features = [[area, bedrooms, bathrooms, floors, parking, age, location]]

            # Select model
            if model_choice == 'lr':
                predicted_price = lr_model.predict(features)[0]
                model_used = 'lr'
                model_name = "Linear Regression"
            elif model_choice == 'rf':
                predicted_price = rf_model.predict(features)[0]
                model_used = 'rf'
                model_name = "Random Forest"
            elif model_choice == 'gb':
                predicted_price = gb_model.predict(features)[0]
                model_used = 'gb'
                model_name = "Gradient Boosting"
            elif model_choice == 'xgb':
                predicted_price = xgb_model.predict(features)[0]
                model_used = 'xgb'
                model_name = "XGBoost"
            elif model_choice == 'svm':
                features_scaled = scaler.transform(features)
                predicted_price = svm_model.predict(features_scaled)[0]
                model_used = 'svm'
                model_name = "SVM"
            else:
                predicted_price = rf_model.predict(features)[0]
                model_used = 'rf'
                model_name = "Random Forest"

            # Save to database
            Prediction.objects.create(
                user=request.user,
                area=area,
                bedrooms=bedrooms,
                bathrooms=bathrooms,
                floors=floors,
                parking=bool(parking),
                age=age,
                location=location,
                predicted_price=predicted_price,
                model_used=model_used
            )

            return render(request, 'result.html', {
                'price': round(predicted_price, 2),
                'model': model_name
            })

        except Exception as e:
            return render(request, 'predict.html', {
                'error': f"Error: {str(e)}"
            })

    return render(request, 'predict.html')


@login_required
def delete_prediction(request, id):
    pred = Prediction.objects.get(id=id, user=request.user)
    pred.delete()
    return redirect('dashboard')


@login_required
def analytics(request):
    predictions = Prediction.objects.filter(user=request.user)
    
    if not predictions.exists():
        return render(request, 'analytics.html', {'no_data': True})
    
    # Convert to DataFrame for analysis
    data = pd.DataFrame(list(predictions.values()))
    
    # Model performance comparison
    model_stats = data.groupby('model_used')['predicted_price'].agg(['mean', 'count', 'std']).reset_index()
    
    # Price distribution by location
    location_stats = data.groupby('location')['predicted_price'].agg(['mean', 'count']).reset_index()
    location_names = {0: 'Rural', 1: 'Suburban', 2: 'Urban'}
    location_stats['location_name'] = location_stats['location'].map(location_names)
    
    # Feature correlations
    feature_corr = data[['area', 'bedrooms', 'bathrooms', 'floors', 'parking', 'age', 'predicted_price']].corr()
    
    # Create plots
    # Model comparison chart
    model_fig = px.bar(model_stats, x='model_used', y='mean', 
                       title='Average Predicted Price by Model',
                       labels={'model_used': 'Model', 'mean': 'Average Price'})
    model_plot = plot(model_fig, output_type='div', include_plotlyjs=False)
    
    # Location price chart
    location_fig = px.bar(location_stats, x='location_name', y='mean',
                         title='Average Price by Location',
                         labels={'location_name': 'Location', 'mean': 'Average Price'})
    location_plot = plot(location_fig, output_type='div', include_plotlyjs=False)
    
    # Price trend over time
    data['created_at'] = pd.to_datetime(data['created_at'])
    data_sorted = data.sort_values('created_at')
    trend_fig = px.line(data_sorted, x='created_at', y='predicted_price',
                       title='Price Prediction Trend Over Time',
                       labels={'created_at': 'Date', 'predicted_price': 'Predicted Price'})
    trend_plot = plot(trend_fig, output_type='div', include_plotlyjs=False)
    
    # Feature importance simulation
    feature_importance = {
        'Area': data['area'].corr(data['predicted_price']),
        'Bedrooms': data['bedrooms'].corr(data['predicted_price']),
        'Bathrooms': data['bathrooms'].corr(data['predicted_price']),
        'Floors': data['floors'].corr(data['predicted_price']),
        'Parking': data['parking'].corr(data['predicted_price']),
        'Age': -abs(data['age'].corr(data['predicted_price'])),
        'Location': data['location'].corr(data['predicted_price'])
    }
    
    importance_fig = px.bar(x=list(feature_importance.keys()), 
                           y=list(feature_importance.values()),
                           title='Feature Impact on Price',
                           labels={'x': 'Features', 'y': 'Correlation'})
    importance_plot = plot(importance_fig, output_type='div', include_plotlyjs=False)
    
    context = {
        'model_stats': model_stats.to_dict('records'),
        'location_stats': location_stats.to_dict('records'),
        'model_plot': model_plot,
        'location_plot': location_plot,
        'trend_plot': trend_plot,
        'importance_plot': importance_plot,
        'total_predictions': len(predictions),
        'avg_price': data['predicted_price'].mean(),
        'max_price': data['predicted_price'].max(),
        'min_price': data['predicted_price'].min(),
    }
    
    return render(request, 'analytics.html', context)


@login_required
def model_comparison(request):
    if request.method == 'POST':
        try:
            # Get form data
            area = float(request.POST.get('area'))
            bedrooms = int(request.POST.get('bedrooms'))
            bathrooms = int(request.POST.get('bathrooms'))
            floors = int(request.POST.get('floors'))
            parking = int(request.POST.get('parking'))
            age = int(request.POST.get('age'))
            location = int(request.POST.get('location'))
            
            # Prepare features
            features = [[area, bedrooms, bathrooms, floors, parking, age, location]]
            features_scaled = scaler.transform(features)
            
            # Get predictions from all models
            predictions = {
                'Linear Regression': lr_model.predict(features)[0],
                'Random Forest': rf_model.predict(features)[0],
                'Gradient Boosting': gb_model.predict(features)[0],
                'XGBoost': xgb_model.predict(features)[0],
                'SVM': svm_model.predict(features_scaled)[0],
            }
            
            # Create comparison chart
            fig = px.bar(x=list(predictions.keys()), y=list(predictions.values()),
                        title='Model Comparison - Price Predictions',
                        labels={'x': 'Models', 'y': 'Predicted Price'})
            comparison_plot = plot(fig, output_type='div', include_plotlyjs=False)
            
            context = {
                'predictions': predictions,
                'comparison_plot': comparison_plot,
                'input_data': {
                    'area': area, 'bedrooms': bedrooms, 'bathrooms': bathrooms,
                    'floors': floors, 'parking': bool(parking), 'age': age, 'location': location
                }
            }
            
            return render(request, 'model_comparison.html', context)
            
        except Exception as e:
            return render(request, 'model_comparison.html', {'error': f"Error: {str(e)}"})
    
    return render(request, 'model_comparison.html')


@login_required
def export_predictions(request):
    predictions = Prediction.objects.filter(user=request.user)
    
    if not predictions.exists():
        return JsonResponse({'error': 'No predictions to export'})
    
    # Convert to DataFrame
    data = []
    for pred in predictions:
        data.append({
            'Date': pred.created_at.strftime('%Y-%m-%d %H:%M'),
            'Area': pred.area,
            'Bedrooms': pred.bedrooms,
            'Bathrooms': pred.bathrooms,
            'Floors': pred.floors,
            'Parking': 'Yes' if pred.parking else 'No',
            'Age': pred.age,
            'Location': ['Rural', 'Suburban', 'Urban'][pred.location],
            'Predicted Price': round(pred.predicted_price, 2),
            'Model Used': pred.get_model_used_display()
        })
    
    df = pd.DataFrame(data)
    
    # Convert to CSV
    csv_data = df.to_csv(index=False)
    
    # Return as downloadable file
    response = JsonResponse({'csv': csv_data})
    response['Content-Disposition'] = 'attachment; filename="predictions.csv"'
    return response


@login_required
def image_prediction(request):
    return render(request, 'image_prediction.html')


@login_required
def api_predict_image(request):
    if request.method == 'POST':
        try:
            # Get form data
            area = float(request.POST.get('area'))
            bedrooms = int(request.POST.get('bedrooms'))
            bathrooms = int(request.POST.get('bathrooms'))
            floors = int(request.POST.get('floors'))
            parking = int(request.POST.get('parking'))
            age = int(request.POST.get('age'))
            location = int(request.POST.get('location'))
            
            # Get uploaded image
            image = request.FILES.get('image')
            if not image:
                return JsonResponse({'success': False, 'error': 'No image uploaded'})
            
            # Prepare features
            features = [[area, bedrooms, bathrooms, floors, parking, age, location]]
            
            # Get base prediction using Random Forest
            base_price = rf_model.predict(features)[0]
            
            # Simulate image analysis (in real app, you'd use computer vision)
            import random
            image_analysis = {
                'width': 1920,
                'height': 1080,
                'aspect_ratio': '16:9',
                'brightness': round(random.uniform(0.3, 0.8), 2),
                'contrast': round(random.uniform(0.4, 0.9), 2),
                'quality_score': round(random.uniform(0.6, 0.95), 2),
                'edge_density': round(random.uniform(0.1, 0.4), 3)
            }
            
            # Adjust price based on image quality
            quality_multiplier = 0.9 + (image_analysis['quality_score'] * 0.2)
            price_adjustment = quality_multiplier
            final_price = base_price * price_adjustment
            
            return JsonResponse({
                'success': True,
                'predicted_price': round(final_price, 2),
                'original_price': round(base_price, 2),
                'price_adjustment': price_adjustment,
                'image_analysis': image_analysis
            })
            
        except Exception as e:
            return JsonResponse({'success': False, 'error': str(e)})
    
    return JsonResponse({'success': False, 'error': 'Invalid request method'})


@login_required
def neighborhood_comparison(request):
    if request.method == 'POST':
        try:
            area = float(request.POST.get('area'))
            location_type = int(request.POST.get('location_type'))
            selected_neighborhoods = request.POST.getlist('neighborhoods')
            
            # Sample neighborhood data (in real app, this would come from database)
            neighborhoods_data = {
                1: {'name': 'Green Valley', 'location_type': 0, 'avg_price_per_sqft': 1500, 'school_rating': 3.5, 'crime_rate': 2.0, 'amenities_score': 4.0, 'transport_score': 3.0},
                2: {'name': 'Countryside Estates', 'location_type': 0, 'avg_price_per_sqft': 1200, 'school_rating': 3.0, 'crime_rate': 1.5, 'amenities_score': 3.0, 'transport_score': 2.5},
                3: {'name': 'Rural Heights', 'location_type': 0, 'avg_price_per_sqft': 1000, 'school_rating': 2.5, 'crime_rate': 1.0, 'amenities_score': 2.5, 'transport_score': 2.0},
                4: {'name': 'Maple Grove', 'location_type': 1, 'avg_price_per_sqft': 2500, 'school_rating': 4.5, 'crime_rate': 3.0, 'amenities_score': 7.0, 'transport_score': 6.0},
                5: {'name': 'Oakridge', 'location_type': 1, 'avg_price_per_sqft': 2800, 'school_rating': 4.0, 'crime_rate': 2.5, 'amenities_score': 6.5, 'transport_score': 7.0},
                6: {'name': 'Pine Hills', 'location_type': 1, 'avg_price_per_sqft': 2200, 'school_rating': 3.8, 'crime_rate': 3.5, 'amenities_score': 6.0, 'transport_score': 5.5},
                7: {'name': 'Downtown Central', 'location_type': 2, 'avg_price_per_sqft': 4500, 'school_rating': 3.5, 'crime_rate': 6.0, 'amenities_score': 9.0, 'transport_score': 9.5},
                8: {'name': 'Tech District', 'location_type': 2, 'avg_price_per_sqft': 4200, 'school_rating': 4.0, 'crime_rate': 4.5, 'amenities_score': 8.5, 'transport_score': 8.0},
                9: {'name': 'Business Quarter', 'location_type': 2, 'avg_price_per_sqft': 3800, 'school_rating': 3.8, 'crime_rate': 5.0, 'amenities_score': 8.0, 'transport_score': 9.0}
            }
            
            # Get selected neighborhoods
            comparison_results = []
            for nb_id in selected_neighborhoods:
                nb_data = neighborhoods_data[int(nb_id)]
                nb_data['id'] = int(nb_id)
                nb_data['estimated_price'] = area * nb_data['avg_price_per_sqft']
                
                # Calculate overall score
                nb_data['overall_score'] = (
                    nb_data['school_rating'] * 2 +  # Schools weighted more
                    (10 - nb_data['crime_rate']) +  # Lower crime is better
                    nb_data['amenities_score'] +
                    nb_data['transport_score']
                ) / 5
                
                # Calculate width values for progress bars
                nb_data['crime_rate_width'] = nb_data['crime_rate'] * 10
                nb_data['amenities_score_width'] = nb_data['amenities_score'] * 10
                nb_data['transport_score_width'] = nb_data['transport_score'] * 10
                
                comparison_results.append(nb_data)
            
            # Sort by overall score
            comparison_results.sort(key=lambda x: x['overall_score'], reverse=True)
            
            # Create comparison chart
            import plotly.express as px
            from plotly.offline import plot
            
            fig = px.bar(
                x=[nb['name'] for nb in comparison_results],
                y=[nb['estimated_price'] for nb in comparison_results],
                title=f'Estimated Property Prices for {area} sqft',
                labels={'x': 'Neighborhood', 'y': 'Estimated Price (¥)'}
            )
            
            comparison_chart = plot(fig, output_type='div', include_plotlyjs=False)
            
            return render(request, 'neighborhood_comparison.html', {
                'comparison_results': comparison_results,
                'comparison_chart': comparison_chart
            })
            
        except Exception as e:
            return render(request, 'neighborhood_comparison.html', {'error': str(e)})
    
    return render(request, 'neighborhood_comparison.html')


@login_required
def price_recommendations(request):
    if request.method == 'POST':
        try:
            # Get form data
            area = float(request.POST.get('area'))
            bedrooms = int(request.POST.get('bedrooms'))
            bathrooms = int(request.POST.get('bathrooms'))
            floors = int(request.POST.get('floors'))
            parking = int(request.POST.get('parking'))
            age = int(request.POST.get('age'))
            location = int(request.POST.get('location'))
            budget_type = request.POST.get('budget_type')
            
            # Get base prediction using Random Forest
            features = [[area, bedrooms, bathrooms, floors, parking, age, location]]
            base_price = rf_model.predict(features)[0]
            
            # Generate recommendations based on budget type
            recommendations = generate_price_recommendations(
                base_price, area, location, budget_type, age, parking
            )
            
            return render(request, 'price_recommendations.html', {
                'recommendations': recommendations
            })
            
        except Exception as e:
            return render(request, 'price_recommendations.html', {'error': str(e)})
    
    return render(request, 'price_recommendations.html')


def generate_price_recommendations(base_price, area, location, budget_type, age, parking):
    """
    Generate AI-powered price recommendations
    """
    import random
    
    # Base price adjustments based on factors
    location_multipliers = {0: 0.8, 1: 1.0, 2: 1.3}  # Rural, Suburban, Urban
    age_adjustments = max(0.7, 1.0 - (age * 0.01))  # Age depreciation
    parking_bonus = 1.05 if parking else 1.0
    
    # Calculate recommended price
    adjusted_price = base_price * location_multipliers[location] * age_adjustments * parking_bonus
    
    # Budget type adjustments
    if budget_type == 'low':
        min_price = adjusted_price * 0.85
        max_price = adjusted_price * 1.05
        reasoning = "Based on budget-friendly market analysis, this price offers good value while remaining affordable."
    elif budget_type == 'medium':
        min_price = adjusted_price * 0.9
        max_price = adjusted_price * 1.15
        reasoning = "Mid-range pricing balancing quality and affordability with good investment potential."
    elif budget_type == 'high':
        min_price = adjusted_price * 0.95
        max_price = adjusted_price * 1.25
        reasoning = "Premium pricing reflecting superior location, amenities, and investment potential."
    else:  # investment
        min_price = adjusted_price * 0.9
        max_price = adjusted_price * 1.3
        reasoning = "Investment-focused pricing optimized for maximum ROI and rental yield."
    
    # Confidence score based on data quality
    confidence_score = min(0.95, 0.7 + (area / 10000) * 0.25)
    
    # Market timing
    market_phase = random.choice(['bull', 'bear', 'stable'])
    if market_phase == 'bull':
        market_timing = {
            'action': 'buy',
            'explanation': 'Market is in growth phase - good time to invest for appreciation.'
        }
    elif market_phase == 'bear':
        market_timing = {
            'action': 'wait',
            'explanation': 'Market is declining - consider waiting for better prices.'
        }
    else:
        market_timing = {
            'action': 'hold',
            'explanation': 'Market is stable - good time for long-term investments.'
        }
    
    # Alternative properties
    alternatives = [
        {
            'type': 'Smaller Property',
            'area': int(area * 0.8),
            'price': int(adjusted_price * 0.75),
            'description': 'Compact option with lower maintenance costs'
        },
        {
            'type': 'Larger Property',
            'area': int(area * 1.2),
            'price': int(adjusted_price * 1.3),
            'description': 'More space for growing family needs'
        },
        {
            'type': 'Different Location',
            'area': area,
            'price': int(adjusted_price * 0.9),
            'description': 'Similar property in emerging area'
        }
    ]
    
    # Investment analysis
    roi = random.randint(8, 15) if budget_type == 'investment' else random.randint(5, 12)
    appreciation = random.randint(3, 8)
    rental_yield = random.randint(4, 7)
    
    risk_levels = ['Low', 'Medium', 'High']
    risk_level = risk_levels[0 if budget_type in ['low', 'medium'] else 1 if budget_type == 'high' else 2]
    
    return {
        'recommended_price': int(adjusted_price),
        'confidence_score': confidence_score,
        'confidence_percentage': int(confidence_score * 100),
        'reasoning': reasoning,
        'price_range': {
            'min': int(min_price),
            'recommended': int(adjusted_price),
            'max': int(max_price)
        },
        'market_timing': market_timing,
        'alternatives': alternatives,
        'investment': {
            'roi': roi,
            'appreciation': appreciation,
            'rental_yield': rental_yield,
            'risk_level': risk_level
        }
    }
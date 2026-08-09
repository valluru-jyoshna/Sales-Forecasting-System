import os
import io
import base64
import pandas as pd
from django.shortcuts import render, redirect
from django.contrib import messages
from django.http import JsonResponse, HttpResponse
from django.db import transaction
from django.db.models import Sum
from django.conf import settings

from .models import SalesData, ModelMetric, ForecastResult, CustomerSegment
from .forms import CSVUploadForm, ForecastRequestForm

import ml_engine.preprocessor as preprocessor
import ml_engine.model_trainer as model_trainer
import ml_engine.forecaster as forecaster
import ml_engine.visualizer as visualizer
import ml_engine.segmentation as segmentation

def get_db_sales_dataframe() -> pd.DataFrame:
    """Helper function to load SalesData from SQLite into a Pandas DataFrame."""
    qs = SalesData.objects.all().values('date', 'sales', 'quantity', 'unit_price', 'category', 'customer_id')
    if not qs.exists():
        return pd.DataFrame()
    df = pd.DataFrame(list(qs))
    df['date'] = pd.to_datetime(df['date'])
    df = df.rename(columns={'date': 'Date', 'sales': 'Sales', 'quantity': 'Quantity', 
                            'unit_price': 'UnitPrice', 'category': 'Category', 'customer_id': 'CustomerID'})
    return df


def run_pipeline_for_current_data(steps: int = 30):
    """Executes the decoupled ML pipeline on current database sales records."""
    df_raw = get_db_sales_dataframe()
    if df_raw.empty:
        return None
        
    df_clean = preprocessor.clean_data(df_raw)
    daily_df = preprocessor.aggregate_daily_sales(df_clean)
    
    if len(daily_df) < 35:
        raise ValueError("Insufficient data points. Need at least 35 daily observations to extract lag/rolling features.")
        
    feature_df, feature_cols = preprocessor.create_features(daily_df)
    train_results = model_trainer.train_and_evaluate(feature_df, feature_cols)
    
    # Save metrics to DB
    with transaction.atomic():
        ModelMetric.objects.all().delete()
        for m_key, m_data in train_results['metrics'].items():
            model_disp_name = "Linear Regression" if m_key == 'linear_regression' else "Decision Tree Regression"
            is_best = (model_disp_name == train_results['best_model_name'])
            ModelMetric.objects.create(
                model_name=model_disp_name,
                mae=m_data['mae'],
                rmse=m_data['rmse'],
                r2_score=m_data['r2'],
                is_best=is_best
            )
            
    # Generate Forecast
    future_df = forecaster.generate_future_forecast(daily_df, steps=steps)
    
    with transaction.atomic():
        ForecastResult.objects.all().delete()
        for _, row in future_df.iterrows():
            ForecastResult.objects.create(
                date=row['Date'],
                forecasted_sales=row['Forecasted_Sales'],
                model_used=train_results['best_model_name']
            )
            
    # Customer Segmentation if customer data available
    seg_results = segmentation.perform_segmentation(df_clean)
    if seg_results.get('status') == 'success':
        with transaction.atomic():
            CustomerSegment.objects.all().delete()
            for cs in seg_results['customer_segments']:
                CustomerSegment.objects.create(
                    customer_id=cs['CustomerID'],
                    recency=cs['Recency'],
                    frequency=cs['Frequency'],
                    monetary=cs['Monetary'],
                    segment_name=cs['Segment'],
                    cluster_id=0
                )
                
    charts = visualizer.generate_all_charts(daily_df, train_results, future_df)
    return {
        'daily_df': daily_df,
        'train_results': train_results,
        'future_df': future_df,
        'seg_results': seg_results,
        'charts': charts
    }


def dashboard_view(request):
    """Main Dashboard View displaying sales statistics, metrics summary, charts, and forecasts."""
    sales_qs = SalesData.objects.all()
    metrics_qs = ModelMetric.objects.all()
    forecast_qs = ForecastResult.objects.all()
    
    if not sales_qs.exists():
        # Check if sample CSV exists to auto-seed if requested
        return render(request, 'sales_app/dashboard.html', {
            'has_data': False,
            'upload_form': CSVUploadForm()
        })
        
    df_raw = get_db_sales_dataframe()
    daily_df = preprocessor.aggregate_daily_sales(df_raw)
    
    # Calculate summary KPIs
    total_sales = sales_qs.aggregate(total=Sum('sales'))['total'] or 0.0
    total_records = sales_qs.count()
    avg_daily_sales = daily_df['Sales'].mean() if not daily_df.empty else 0.0
    
    best_metric = metrics_qs.filter(is_best=True).first()
    best_model_name = best_metric.model_name if best_metric else "N/A"
    best_r2 = best_metric.r2_score if best_metric else 0.0
    best_rmse = best_metric.rmse if best_metric else 0.0
    
    # Generate/fetch charts
    chart_dir = os.path.join(settings.MEDIA_ROOT, 'generated_charts')
    charts = {}
    chart_names = ['sales_trends', 'actual_vs_predicted', 'future_forecast', 'model_comparison']
    
    for name in chart_names:
        c_path = os.path.join(chart_dir, f"{name}.png")
        if os.path.exists(c_path):
            with open(c_path, "rb") as image_file:
                b64 = base64.b64encode(image_file.read()).decode('utf-8')
                charts[name] = f"data:image/png;base64,{b64}"
                
    context = {
        'has_data': True,
        'total_sales': round(total_sales, 2),
        'total_records': total_records,
        'total_days': len(daily_df),
        'avg_daily_sales': round(avg_daily_sales, 2),
        'best_model_name': best_model_name,
        'best_r2': round(best_r2, 4),
        'best_rmse': round(best_rmse, 2),
        'metrics': metrics_qs,
        'recent_forecasts': forecast_qs[:10],
        'charts': charts
    }
    return render(request, 'sales_app/dashboard.html', context)


def upload_csv_view(request):
    """View to handle CSV file upload, clean data, and execute ML training."""
    if request.method == 'POST':
        form = CSVUploadForm(request.POST, request.FILES)
        if form.is_valid():
            csv_file = request.FILES['csv_file']
            try:
                # Read uploaded CSV into DataFrame
                df = pd.read_csv(csv_file)
                clean_df = preprocessor.clean_data(df)
                
                # Ingest into SQLite database
                with transaction.atomic():
                    SalesData.objects.all().delete()
                    records = []
                    for _, row in clean_df.iterrows():
                        records.append(SalesData(
                            date=row['Date'].strftime('%Y-%m-%d'),
                            sales=float(row['Sales']),
                            quantity=int(row.get('Quantity', 1)),
                            unit_price=float(row.get('UnitPrice', 0.0)),
                            category=str(row.get('Category', '')) if pd.notna(row.get('Category')) else None,
                            customer_id=str(row.get('CustomerID', '')) if pd.notna(row.get('CustomerID')) else None
                        ))
                    SalesData.objects.bulk_create(records)
                    
                # Run ML pipeline
                run_pipeline_for_current_data(steps=30)
                messages.success(request, f"Successfully uploaded {len(records)} sales records and executed ML pipeline!")
                return redirect('dashboard')
                
            except Exception as e:
                messages.error(request, f"Error processing CSV file: {str(e)}")
        else:
            messages.error(request, "Invalid form submission. Please upload a valid CSV file.")
    else:
        form = CSVUploadForm()
        
    return render(request, 'sales_app/upload.html', {'form': form})


def load_sample_data_view(request):
    """Seeds database with sample_sales_data.csv for instant testing."""
    csv_path = os.path.join(settings.BASE_DIR, 'sample_sales_data.csv')
    if not os.path.exists(csv_path):
        from generate_data import generate_sample_sales_csv
        generate_sample_sales_csv(csv_path)
        
    try:
        df = pd.read_csv(csv_path)
        clean_df = preprocessor.clean_data(df)
        
        with transaction.atomic():
            SalesData.objects.all().delete()
            records = [
                SalesData(
                    date=row['Date'].strftime('%Y-%m-%d'),
                    sales=float(row['Sales']),
                    quantity=int(row.get('Quantity', 1)),
                    unit_price=float(row.get('UnitPrice', 0.0)),
                    category=str(row.get('Category', '')) if pd.notna(row.get('Category')) else None,
                    customer_id=str(row.get('CustomerID', '')) if pd.notna(row.get('CustomerID')) else None
                ) for _, row in clean_df.iterrows()
            ]
            SalesData.objects.bulk_create(records)
            
        run_pipeline_for_current_data(steps=30)
        messages.success(request, f"Loaded sample dataset ({len(records)} records) and trained ML models!")
    except Exception as e:
        messages.error(request, f"Failed to load sample data: {str(e)}")
        
    return redirect('dashboard')


def models_view(request):
    """View to show detailed model evaluation comparison and metrics."""
    metrics = ModelMetric.objects.all()
    chart_dir = os.path.join(settings.MEDIA_ROOT, 'generated_charts')
    charts = {}
    
    for name in ['actual_vs_predicted', 'model_comparison']:
        c_path = os.path.join(chart_dir, f"{name}.png")
        if os.path.exists(c_path):
            with open(c_path, "rb") as f:
                charts[name] = f"data:image/png;base64,{base64.b64encode(f.read()).decode('utf-8')}"
                
    return render(request, 'sales_app/models.html', {
        'metrics': metrics,
        'charts': charts
    })


def forecast_view(request):
    """View to select forecast horizon and view future predicted sales."""
    days = 30
    if request.method == 'POST':
        form = ForecastRequestForm(request.POST)
        if form.is_valid():
            days = int(form.cleaned_data['forecast_days'])
            try:
                run_pipeline_for_current_data(steps=days)
                messages.success(request, f"Updated forecast horizon to next {days} days.")
            except Exception as e:
                messages.error(request, f"Forecast error: {str(e)}")
    else:
        form = ForecastRequestForm(initial={'forecast_days': days})
        
    forecasts = ForecastResult.objects.all()
    chart_path = os.path.join(settings.MEDIA_ROOT, 'generated_charts', 'future_forecast.png')
    chart_b64 = ""
    if os.path.exists(chart_path):
        with open(chart_path, "rb") as f:
            chart_b64 = f"data:image/png;base64,{base64.b64encode(f.read()).decode('utf-8')}"
            
    return render(request, 'sales_app/forecast.html', {
        'form': form,
        'forecasts': forecasts,
        'chart_b64': chart_b64,
        'days': days
    })


def segmentation_view(request):
    """View to show K-Means customer RFM segmentation results."""
    segments = CustomerSegment.objects.all()
    chart_path = os.path.join(settings.MEDIA_ROOT, 'generated_charts', 'customer_segmentation.png')
    chart_b64 = ""
    if os.path.exists(chart_path):
        with open(chart_path, "rb") as f:
            chart_b64 = f"data:image/png;base64,{base64.b64encode(f.read()).decode('utf-8')}"
            
    # Group segment counts
    segment_stats = {}
    for s in segments:
        name = s.segment_name
        if name not in segment_stats:
            segment_stats[name] = {'count': 0, 'total_monetary': 0.0, 'avg_recency': 0.0}
        segment_stats[name]['count'] += 1
        segment_stats[name]['total_monetary'] += s.monetary
        
    return render(request, 'sales_app/segmentation.html', {
        'segments': segments[:50],
        'segment_stats': segment_stats,
        'chart_b64': chart_b64
    })

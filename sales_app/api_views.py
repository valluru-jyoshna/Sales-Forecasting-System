import json
import pandas as pd
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.db import transaction

from .models import SalesData, ModelMetric, ForecastResult, CustomerSegment
import ml_engine.preprocessor as preprocessor
import ml_engine.forecaster as forecaster
from .views import run_pipeline_for_current_data

def api_sales_list(request):
    """
    GET /api/sales/
    Returns historical sales data with optional date filtering.
    Params: ?start_date=YYYY-MM-DD&end_date=YYYY-MM-DD&limit=100
    """
    try:
        qs = SalesData.objects.all().order_by('date')
        start_date = request.GET.get('start_date')
        end_date = request.GET.get('end_date')
        limit = int(request.GET.get('limit', 500))
        
        if start_date:
            qs = qs.filter(date__gte=start_date)
        if end_date:
            qs = qs.filter(date__lte=end_date)
            
        data = list(qs[:limit].values('id', 'date', 'sales', 'quantity', 'unit_price', 'category', 'customer_id'))
        return JsonResponse({
            'status': 'success',
            'count': len(data),
            'total_in_db': SalesData.objects.count(),
            'sales': data
        })
    except Exception as e:
        return JsonResponse({'status': 'error', 'message': str(e)}, status=400)


@csrf_exempt
def api_sales_upload(request):
    """
    POST /api/sales/upload/
    Programmatically upload historical sales CSV data via API.
    """
    if request.method != 'POST':
        return JsonResponse({'status': 'error', 'message': 'HTTP POST required.'}, status=405)
        
    if 'file' not in request.FILES and 'csv_file' not in request.FILES:
        return JsonResponse({'status': 'error', 'message': 'No CSV file provided in request.'}, status=400)
        
    csv_file = request.FILES.get('file') or request.FILES.get('csv_file')
    if not csv_file.name.endswith('.csv'):
        return JsonResponse({'status': 'error', 'message': 'File must be a .csv format.'}, status=400)
        
    try:
        df = pd.read_csv(csv_file)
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
        
        return JsonResponse({
            'status': 'success',
            'message': f"Uploaded {len(records)} records and retrained forecasting models.",
            'inserted_count': len(records)
        }, status=201)
    except Exception as e:
        return JsonResponse({'status': 'error', 'message': str(e)}, status=400)


def api_metrics(request):
    """
    GET /api/metrics/
    Returns evaluation metrics (MAE, RMSE, R²) for all trained models.
    """
    metrics = list(ModelMetric.objects.all().values('model_name', 'mae', 'rmse', 'r2_score', 'is_best', 'trained_at'))
    if not metrics:
        return JsonResponse({'status': 'warning', 'message': 'No trained model metrics found. Please upload sales data.'}, status=404)
        
    return JsonResponse({
        'status': 'success',
        'count': len(metrics),
        'metrics': metrics
    })


def api_forecast(request):
    """
    GET /api/forecast/
    Returns future predicted sales values.
    Param: ?days=30
    """
    try:
        days = int(request.GET.get('days', 30))
        qs = ForecastResult.objects.all().order_by('date')
        
        # If requested horizon differs from DB cache, recalculate
        if qs.count() != days and SalesData.objects.exists():
            run_pipeline_for_current_data(steps=days)
            qs = ForecastResult.objects.all().order_by('date')
            
        data = list(qs.values('date', 'forecasted_sales', 'model_used'))
        return JsonResponse({
            'status': 'success',
            'horizon_days': len(data),
            'forecast': data
        })
    except Exception as e:
        return JsonResponse({'status': 'error', 'message': str(e)}, status=400)


@csrf_exempt
def api_predict(request):
    """
    POST /api/predict/
    Accepts target prediction date or feature values to forecast sales for a custom future date.
    Body JSON example: {"date": "2026-09-15"}
    """
    if request.method != 'POST':
        return JsonResponse({'status': 'error', 'message': 'HTTP POST required.'}, status=405)
        
    try:
        body = json.loads(request.body.decode('utf-8')) if request.body else {}
        target_date_str = body.get('date')
        
        if not target_date_str:
            return JsonResponse({'status': 'error', 'message': 'Missing required parameter "date" (YYYY-MM-DD).'}, status=400)
            
        target_date = pd.to_datetime(target_date_str, errors='coerce')
        if pd.isna(target_date):
            return JsonResponse({'status': 'error', 'message': 'Invalid date format. Use YYYY-MM-DD.'}, status=400)
            
        qs = SalesData.objects.all().order_by('date')
        if not qs.exists():
            return JsonResponse({'status': 'error', 'message': 'No historical sales data found to generate baseline features.'}, status=400)
            
        last_date = pd.to_datetime(qs.last().date)
        if target_date <= last_date:
            return JsonResponse({'status': 'error', 'message': f'Target date must be after last historical date ({last_date.strftime("%Y-%m-%d")}).'}, status=400)
            
        diff_days = (target_date - last_date).days
        if diff_days > 365:
            return JsonResponse({'status': 'error', 'message': 'Target date cannot exceed 365 days into the future.'}, status=400)
            
        df_raw = get_db_sales_dataframe()
        daily_df = preprocessor.aggregate_daily_sales(preprocessor.clean_data(df_raw))
        future_df = forecaster.generate_future_forecast(daily_df, steps=diff_days)
        
        match = future_df[future_df['Date'] == target_date.strftime('%Y-%m-%d')]
        if match.empty:
            predicted_value = float(future_df.iloc[-1]['Forecasted_Sales'])
        else:
            predicted_value = float(match.iloc[0]['Forecasted_Sales'])
            
        best_metric = ModelMetric.objects.filter(is_best=True).first()
        model_name = best_metric.model_name if best_metric else "Serialized Model"
        
        return JsonResponse({
            'status': 'success',
            'target_date': target_date.strftime('%Y-%m-%d'),
            'predicted_sales': round(predicted_value, 2),
            'model_used': model_name,
            'days_ahead': diff_days
        })
        
    except Exception as e:
        return JsonResponse({'status': 'error', 'message': str(e)}, status=400)


def api_segmentation(request):
    """
    GET /api/segmentation/
    Returns K-Means customer RFM segments.
    """
    segments = list(CustomerSegment.objects.all().values('customer_id', 'recency', 'frequency', 'monetary', 'segment_name'))
    return JsonResponse({
        'status': 'success',
        'count': len(segments),
        'segments': segments
    })

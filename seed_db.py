import os
import django

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'sales_project.settings')
django.setup()

from sales_app.views import load_sample_data_view
from django.test.client import RequestFactory

def seed():
    print("=== Seeding Django Database with Sample Sales Data & Running ML Pipeline ===")
    factory = RequestFactory()
    request = factory.get('/load-sample/')
    from django.contrib.messages.storage.fallback import FallbackStorage
    setattr(request, 'session', {})
    setattr(request, '_messages', FallbackStorage(request))
    
    response = load_sample_data_view(request)
    print(f"Seed view response status: {response.status_code}")
    
    from sales_app.models import SalesData, ModelMetric, ForecastResult, CustomerSegment
    print(f"Total SalesData records in DB: {SalesData.objects.count()}")
    print("Model Metrics:")
    for m in ModelMetric.objects.all():
        print(f"  - {m.model_name}: MAE={m.mae:.2f}, RMSE={m.rmse:.2f}, R2={m.r2_score:.4f} (Best={m.is_best})")
    print(f"Total Forecast Result records: {ForecastResult.objects.count()}")
    print(f"Total Customer Segment records: {CustomerSegment.objects.count()}")
    print("=== Database Seeding Complete! ===")

if __name__ == '__main__':
    seed()

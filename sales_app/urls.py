from django.urls import path
from . import views, api_views

urlpatterns = [
    # Web Dashboard & UI Views
    path('', views.dashboard_view, name='dashboard'),
    path('upload/', views.upload_csv_view, name='upload_csv'),
    path('load-sample/', views.load_sample_data_view, name='load_sample_data'),
    path('models/', views.models_view, name='models_overview'),
    path('forecast/', views.forecast_view, name='forecast_workspace'),
    path('segmentation/', views.segmentation_view, name='segmentation_overview'),

    # REST API Endpoints
    path('api/sales/', api_views.api_sales_list, name='api_sales_list'),
    path('api/sales/upload/', api_views.api_sales_upload, name='api_sales_upload'),
    path('api/metrics/', api_views.api_metrics, name='api_metrics'),
    path('api/forecast/', api_views.api_forecast, name='api_forecast'),
    path('api/predict/', api_views.api_predict, name='api_predict'),
    path('api/segmentation/', api_views.api_segmentation, name='api_segmentation'),
]

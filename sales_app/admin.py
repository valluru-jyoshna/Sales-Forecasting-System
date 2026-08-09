from django.contrib import admin
from .models import SalesData, ModelMetric, ForecastResult, CustomerSegment

@admin.register(SalesData)
class SalesDataAdmin(admin.ModelAdmin):
    list_display = ('date', 'sales', 'quantity', 'unit_price', 'category', 'customer_id')
    list_filter = ('category', 'date')
    search_fields = ('customer_id', 'category')
    date_hierarchy = 'date'

@admin.register(ModelMetric)
class ModelMetricAdmin(admin.ModelAdmin):
    list_display = ('model_name', 'mae', 'rmse', 'r2_score', 'is_best', 'trained_at')
    list_filter = ('is_best', 'trained_at')

@admin.register(ForecastResult)
class ForecastResultAdmin(admin.ModelAdmin):
    list_display = ('date', 'forecasted_sales', 'model_used', 'created_at')
    date_hierarchy = 'date'

@admin.register(CustomerSegment)
class CustomerSegmentAdmin(admin.ModelAdmin):
    list_display = ('customer_id', 'segment_name', 'monetary', 'frequency', 'recency', 'cluster_id')
    list_filter = ('segment_name', 'cluster_id')
    search_fields = ('customer_id',)

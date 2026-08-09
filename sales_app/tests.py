import os
import json
import pandas as pd
from django.test import TestCase, Client
from django.urls import reverse

from sales_app.models import SalesData, ModelMetric, ForecastResult, CustomerSegment
import ml_engine.preprocessor as preprocessor
import ml_engine.model_trainer as model_trainer
import ml_engine.forecaster as forecaster
import ml_engine.segmentation as segmentation
from generate_data import generate_sample_sales_csv


class MLEngineTestCase(TestCase):
    def setUp(self):
        self.csv_path = "test_sample_sales.csv"
        generate_sample_sales_csv(self.csv_path, days=100)
        self.raw_df = pd.read_csv(self.csv_path)

    def tearDown(self):
        if os.path.exists(self.csv_path):
            os.remove(self.csv_path)

    def test_clean_data_and_aggregation(self):
        clean_df = preprocessor.clean_data(self.raw_df)
        self.assertIn('Date', clean_df.columns)
        self.assertIn('Sales', clean_df.columns)
        self.assertFalse(clean_df['Sales'].isnull().any())
        
        daily_df = preprocessor.aggregate_daily_sales(clean_df)
        self.assertEqual(len(daily_df), 100)

    def test_feature_engineering(self):
        clean_df = preprocessor.clean_data(self.raw_df)
        daily_df = preprocessor.aggregate_daily_sales(clean_df)
        feature_df, feature_cols = preprocessor.create_features(daily_df)
        
        expected_cols = ['Year', 'Month', 'Day', 'DayOfWeek', 'Sales_Lag_1', 'Sales_Lag_7', 'Rolling_Mean_7']
        for col in expected_cols:
            self.assertIn(col, feature_cols)
        self.assertGreater(len(feature_df), 50)

    def test_model_training_and_joblib_export(self):
        clean_df = preprocessor.clean_data(self.raw_df)
        daily_df = preprocessor.aggregate_daily_sales(clean_df)
        feature_df, feature_cols = preprocessor.create_features(daily_df)
        
        test_model_dir = "media/test_trained_models"
        train_results = model_trainer.train_and_evaluate(feature_df, feature_cols, model_dir=test_model_dir)
        
        self.assertIn(train_results['best_model_name'], ["Linear Regression", "Decision Tree Regression"])
        self.assertTrue(os.path.exists(train_results['best_model_path']))
        self.assertTrue(os.path.exists(train_results['scaler_path']))

    def test_future_forecasting(self):
        clean_df = preprocessor.clean_data(self.raw_df)
        daily_df = preprocessor.aggregate_daily_sales(clean_df)
        feature_df, feature_cols = preprocessor.create_features(daily_df)
        
        test_model_dir = "media/test_trained_models"
        model_trainer.train_and_evaluate(feature_df, feature_cols, model_dir=test_model_dir)
        
        future_df = forecaster.generate_future_forecast(daily_df, steps=14, model_dir=test_model_dir)
        self.assertEqual(len(future_df), 14)

    def test_kmeans_segmentation(self):
        clean_df = preprocessor.clean_data(self.raw_df)
        seg_results = segmentation.perform_segmentation(clean_df, n_clusters=3, output_dir="media/test_charts")
        self.assertEqual(seg_results['status'], 'success')


class SalesModelsTestCase(TestCase):
    def test_sales_data_creation(self):
        item = SalesData.objects.create(
            date='2024-01-01',
            sales=150.50,
            quantity=2,
            unit_price=75.25,
            category='Electronics',
            customer_id='CUST-1001'
        )
        self.assertEqual(str(item), '2024-01-01 - $150.50')

    def test_model_metric_creation(self):
        metric = ModelMetric.objects.create(
            model_name='Linear Regression',
            mae=12.5,
            rmse=18.2,
            r2_score=0.85,
            is_best=True
        )
        self.assertEqual(str(metric), 'Linear Regression (R²: 0.8500)')

    def test_forecast_result_creation(self):
        forecast = ForecastResult.objects.create(
            date='2026-01-01',
            forecasted_sales=520.75,
            model_used='Linear Regression'
        )
        self.assertEqual(str(forecast), 'Forecast 2026-01-01: $520.75')


class SalesViewsTestCase(TestCase):
    def setUp(self):
        self.client = Client()

    def test_dashboard_empty_view(self):
        response = self.client.get(reverse('dashboard'))
        self.assertEqual(response.status_code, 200)

    def test_load_sample_data_view(self):
        response = self.client.get(reverse('load_sample_data'))
        self.assertEqual(response.status_code, 302)

    def test_models_overview_view(self):
        self.client.get(reverse('load_sample_data'))
        response = self.client.get(reverse('models_overview'))
        self.assertEqual(response.status_code, 200)


class SalesAPITestCase(TestCase):
    def setUp(self):
        self.client = Client()
        self.client.get(reverse('load_sample_data'))

    def test_api_sales_list(self):
        response = self.client.get(reverse('api_sales_list'))
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.content)
        self.assertEqual(data['status'], 'success')

    def test_api_metrics(self):
        response = self.client.get(reverse('api_metrics'))
        self.assertEqual(response.status_code, 200)

    def test_api_forecast(self):
        response = self.client.get(reverse('api_forecast'))
        self.assertEqual(response.status_code, 200)

    def test_api_predict(self):
        last_date = SalesData.objects.order_by('date').last().date
        next_date_str = (last_date + pd.Timedelta(days=5)).strftime('%Y-%m-%d')
        response = self.client.post(
            reverse('api_predict'),
            data=json.dumps({'date': next_date_str}),
            content_type='application/json'
        )
        self.assertEqual(response.status_code, 200)

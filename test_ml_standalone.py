import os
import pandas as pd
from generate_data import generate_sample_sales_csv
from ml_engine.preprocessor import clean_data, aggregate_daily_sales, create_features
from ml_engine.model_trainer import train_and_evaluate
from ml_engine.forecaster import generate_future_forecast
from ml_engine.visualizer import generate_all_charts
from ml_engine.segmentation import perform_segmentation

def run_phase1_ml_test():
    print("=== Testing Phase 1: Decoupled ML Engine ===")
    
    # 1. Generate Sample Data
    csv_path = "sample_sales_data.csv"
    if not os.path.exists(csv_path):
        generate_sample_sales_csv(csv_path)
    
    raw_df = pd.read_csv(csv_path)
    print(f"1. Ingested raw dataset shape: {raw_df.shape}")
    
    # 2. Data Cleaning & Aggregation
    clean_df = clean_data(raw_df)
    daily_df = aggregate_daily_sales(clean_df)
    print(f"2. Daily aggregated time series shape: {daily_df.shape}")
    
    # 3. Feature Engineering
    feature_df, feature_cols = create_features(daily_df)
    print(f"3. Feature engineering completed. Features ({len(feature_cols)}): {feature_cols}")
    print(f"   Processed dataset shape: {feature_df.shape}")
    
    # 4. Model Training & Evaluation
    print("4. Training Linear Regression & Decision Tree models...")
    train_results = train_and_evaluate(feature_df, feature_cols)
    best_model_name = train_results['best_model_name']
    metrics = train_results['metrics']
    
    print(f"\n--- Model Evaluation Results ---")
    print(f"Linear Regression -> MAE: {metrics['linear_regression']['mae']:.2f}, RMSE: {metrics['linear_regression']['rmse']:.2f}, R2: {metrics['linear_regression']['r2']:.4f}")
    print(f"Decision Tree     -> MAE: {metrics['decision_tree']['mae']:.2f}, RMSE: {metrics['decision_tree']['rmse']:.2f}, R2: {metrics['decision_tree']['r2']:.4f}")
    print(f"Best Selected Model: {best_model_name}")
    print(f"Saved artifacts: {train_results['best_model_path']}, {train_results['scaler_path']}")
    
    # 5. Future Forecasting
    print("\n5. Generating 30-day future sales forecast...")
    future_df = generate_future_forecast(daily_df, steps=30)
    print(f"   Generated {len(future_df)} forecast rows.")
    print("   First 5 forecasted days:")
    print(future_df.head())
    
    # 6. Visualizations
    print("\n6. Generating Matplotlib visual charts...")
    charts = generate_all_charts(daily_df, train_results, future_df)
    for chart_name, data in charts.items():
        print(f"   Generated chart '{chart_name}': {data['path']} (Base64 len: {len(data['base64'])})")
        
    # 7. Customer Segmentation (K-Means)
    print("\n7. Running Customer K-Means RFM Segmentation...")
    seg_results = perform_segmentation(clean_df, n_clusters=3)
    if seg_results['status'] == 'success':
        print("   Segmentation Successful. Cluster Summaries:")
        for seg in seg_results['cluster_summary']:
            print(f"   - {seg['Segment']}: {seg['Customer_Count']} customers, Avg Monetary: ${seg['Monetary']:.2f}")
    else:
        print(f"   Segmentation note: {seg_results['message']}")
        
    print("\n=== Phase 1 ML Engine Test Completed Successfully! ===")

if __name__ == '__main__':
    run_phase1_ml_test()

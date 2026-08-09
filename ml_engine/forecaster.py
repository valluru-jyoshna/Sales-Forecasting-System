import os
import joblib
import pandas as pd
import numpy as np

def generate_future_forecast(daily_df: pd.DataFrame, steps: int = 30, model_dir: str = 'media/trained_models') -> pd.DataFrame:
    """
    Generate multi-step iterative future sales forecast using saved Joblib model artifacts.
    """
    best_model_path = os.path.join(model_dir, 'best_model.joblib')
    scaler_path = os.path.join(model_dir, 'feature_scaler.joblib')
    meta_path = os.path.join(model_dir, 'model_meta.joblib')
    
    if not (os.path.exists(best_model_path) and os.path.exists(meta_path)):
        raise FileNotFoundError("Trained model artifact not found. Please train models first.")
        
    model = joblib.load(best_model_path)
    scaler = joblib.load(scaler_path)
    meta = joblib.load(meta_path)
    
    feature_cols = meta['feature_cols']
    uses_scaling = meta['uses_scaling']
    
    df_history = daily_df.sort_values('Date').copy()
    last_date = df_history['Date'].max()
    
    # List to hold historical + future sales series for dynamic lag computing
    history_dates = df_history['Date'].tolist()
    history_sales = df_history['Sales'].tolist()
    
    future_rows = []
    
    for i in range(1, steps + 1):
        next_date = last_date + pd.Timedelta(days=i)
        
        # Calendar features
        year = next_date.year
        month = next_date.month
        day = next_date.day
        dayofweek = next_date.dayofweek
        quarter = next_date.quarter
        is_weekend = 1 if dayofweek in [5, 6] else 0
        is_month_start = 1 if next_date.is_month_start else 0
        is_month_end = 1 if next_date.is_month_end else 0
        dayofyear = next_date.dayofyear
        
        # Lag features from history_sales
        lag_1 = history_sales[-1] if len(history_sales) >= 1 else 0.0
        lag_7 = history_sales[-7] if len(history_sales) >= 7 else history_sales[0]
        lag_30 = history_sales[-30] if len(history_sales) >= 30 else history_sales[0]
        
        # Rolling stats from last 7 and 30 observations
        window_7 = history_sales[-7:]
        window_30 = history_sales[-30:]
        
        rolling_mean_7 = float(np.mean(window_7))
        rolling_mean_30 = float(np.mean(window_30))
        rolling_std_7 = float(np.std(window_7)) if len(window_7) > 1 else 0.0
        
        feature_dict = {
            'Year': year,
            'Month': month,
            'Day': day,
            'DayOfWeek': dayofweek,
            'Quarter': quarter,
            'Is_Weekend': is_weekend,
            'Is_Month_Start': is_month_start,
            'Is_Month_End': is_month_end,
            'DayOfYear': dayofyear,
            'Sales_Lag_1': lag_1,
            'Sales_Lag_7': lag_7,
            'Sales_Lag_30': lag_30,
            'Rolling_Mean_7': rolling_mean_7,
            'Rolling_Mean_30': rolling_mean_30,
            'Rolling_Std_7': rolling_std_7
        }
        
        X_future = pd.DataFrame([feature_dict])[feature_cols]
        
        if uses_scaling:
            X_future_input = scaler.transform(X_future)
        else:
            X_future_input = X_future
            
        pred_sales = float(model.predict(X_future_input)[0])
        pred_sales = max(0.0, pred_sales) # Enforce non-negative forecast
        
        # Append prediction to series for subsequent step lag calculations
        history_sales.append(pred_sales)
        history_dates.append(next_date)
        
        future_rows.append({
            'Date': next_date.strftime('%Y-%m-%d'),
            'Forecasted_Sales': round(pred_sales, 2)
        })
        
    return pd.DataFrame(future_rows)

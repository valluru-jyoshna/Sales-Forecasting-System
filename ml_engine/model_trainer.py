import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def train_and_evaluate(feature_df: pd.DataFrame, feature_cols: list[str], target_col: str = 'Sales', model_dir: str = 'media/trained_models') -> dict:
    """
    Train Linear Regression and Decision Tree Regressor models using chronological train/test split.
    Evaluates MAE, RMSE, and R2, selects the best model, and serializes it using Joblib.
    """
    os.makedirs(model_dir, exist_ok=True)
    
    X = feature_df[feature_cols].copy()
    y = feature_df[target_col].copy()
    
    # Chronological Split (80% Train, 20% Test)
    split_idx = int(len(feature_df) * 0.8)
    
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    dates_test = feature_df['Date'].iloc[split_idx:].dt.strftime('%Y-%m-%d').tolist()
    
    # Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Model 1: Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X_train_scaled, y_train)
    y_pred_lr = lr_model.predict(X_test_scaled)
    
    mae_lr = mean_absolute_error(y_test, y_pred_lr)
    rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
    r2_lr = r2_score(y_test, y_pred_lr)
    
    # Model 2: Decision Tree Regression
    dt_model = DecisionTreeRegressor(max_depth=6, min_samples_split=5, random_state=42)
    dt_model.fit(X_train, y_train) # Decision trees don't strictly require scaling, but we fit on unscaled
    y_pred_dt = dt_model.predict(X_test)
    
    mae_dt = mean_absolute_error(y_test, y_pred_dt)
    rmse_dt = np.sqrt(mean_squared_error(y_test, y_pred_dt))
    r2_dt = r2_score(y_test, y_pred_dt)
    
    # Select Best Model based on R2 (higher is better) / RMSE (lower is better)
    if r2_dt > r2_lr:
        best_model_name = "Decision Tree Regression"
        best_model = dt_model
        uses_scaling = False
        winning_metrics = {"mae": mae_dt, "rmse": rmse_dt, "r2": r2_dt}
    else:
        best_model_name = "Linear Regression"
        best_model = lr_model
        uses_scaling = True
        winning_metrics = {"mae": mae_lr, "rmse": rmse_lr, "r2": r2_lr}
        
    # Save Model Artifacts
    best_model_path = os.path.join(model_dir, 'best_model.joblib')
    scaler_path = os.path.join(model_dir, 'feature_scaler.joblib')
    meta_path = os.path.join(model_dir, 'model_meta.joblib')
    
    joblib.dump(best_model, best_model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump({
        'best_model_name': best_model_name,
        'feature_cols': feature_cols,
        'uses_scaling': uses_scaling,
        'metrics': winning_metrics
    }, meta_path)
    
    results = {
        'best_model_name': best_model_name,
        'best_model_path': best_model_path,
        'scaler_path': scaler_path,
        'feature_cols': feature_cols,
        'dates_test': dates_test,
        'y_test': y_test.tolist(),
        'y_pred_lr': y_pred_lr.tolist(),
        'y_pred_dt': y_pred_dt.tolist(),
        'metrics': {
            'linear_regression': {
                'mae': float(mae_lr),
                'rmse': float(rmse_lr),
                'r2': float(r2_lr)
            },
            'decision_tree': {
                'mae': float(mae_dt),
                'rmse': float(rmse_dt),
                'r2': float(r2_dt)
            }
        }
    }
    
    return results

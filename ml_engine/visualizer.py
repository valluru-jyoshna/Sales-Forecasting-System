import os
import io
import base64
import matplotlib
matplotlib.use('Agg') # Non-interactive backend for server rendering
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Apply custom clean styling for Matplotlib charts
plt.style.use('ggplot')
plt.rcParams['font.sans-serif'] = 'Segoe UI, Roboto, Helvetica, Arial, sans-serif'
plt.rcParams['axes.edgecolor'] = '#cbd5e1'
plt.rcParams['axes.linewidth'] = 0.8

def fig_to_base64(fig) -> str:
    """Convert Matplotlib figure to Base64 image data URI string."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=130, facecolor=fig.get_facecolor(), transparent=False)
    buf.seek(0)
    image_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return f"data:image/png;base64,{image_base64}"


def generate_all_charts(daily_df: pd.DataFrame, test_results: dict, future_df: pd.DataFrame, output_dir: str = 'media/generated_charts') -> dict:
    """
    Generate the 4 required Matplotlib charts:
    1. Historical Sales Trends
    2. Actual vs Predicted Sales
    3. Future Forecast
    4. Model Comparison (MAE, RMSE, R2)
    
    Saves PNG files to output_dir and returns base64 data URIs dictionary.
    """
    os.makedirs(output_dir, exist_ok=True)
    charts = {}
    
    # -------------------------------------------------------------
    # Chart 1: Historical Sales Trends
    # -------------------------------------------------------------
    fig1, ax1 = plt.subplots(figsize=(10, 4.5), facecolor='#0f172a')
    ax1.set_facecolor('#1e293b')
    
    dates = pd.to_datetime(daily_df['Date'])
    sales = daily_df['Sales']
    ma_30 = sales.rolling(window=30, min_periods=1).mean()
    
    ax1.plot(dates, sales, color='#38bdf8', alpha=0.55, linewidth=1.2, label='Daily Sales')
    ax1.plot(dates, ma_30, color='#f43f5e', linewidth=2.2, label='30-Day Moving Average')
    
    ax1.set_title('Historical Sales Trends', color='#f8fafc', fontsize=14, pad=12, fontweight='bold')
    ax1.set_xlabel('Date', color='#94a3b8', fontsize=10)
    ax1.set_ylabel('Sales Revenue ($)', color='#94a3b8', fontsize=10)
    ax1.tick_params(colors='#94a3b8')
    ax1.grid(True, linestyle='--', alpha=0.2, color='#64748b')
    ax1.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#f8fafc')
    
    path1 = os.path.join(output_dir, 'sales_trends.png')
    fig1.savefig(path1, bbox_inches='tight', dpi=130, facecolor='#0f172a')
    charts['sales_trends'] = {
        'path': path1,
        'base64': fig_to_base64(fig1)
    }
    
    # -------------------------------------------------------------
    # Chart 2: Actual vs Predicted Sales (Test Set)
    # -------------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(10, 4.5), facecolor='#0f172a')
    ax2.set_facecolor('#1e293b')
    
    test_dates = pd.to_datetime(test_results['dates_test'])
    y_test = test_results['y_test']
    y_pred_lr = test_results['y_pred_lr']
    y_pred_dt = test_results['y_pred_dt']
    
    ax2.plot(test_dates, y_test, color='#f8fafc', linewidth=2.0, label='Actual Sales', linestyle='-')
    ax2.plot(test_dates, y_pred_lr, color='#38bdf8', linewidth=1.8, label='Linear Regression', linestyle='--')
    ax2.plot(test_dates, y_pred_dt, color='#a855f7', linewidth=1.8, label='Decision Tree', linestyle=':')
    
    ax2.set_title('Actual vs Predicted Sales (Test Set Evaluation)', color='#f8fafc', fontsize=14, pad=12, fontweight='bold')
    ax2.set_xlabel('Date', color='#94a3b8', fontsize=10)
    ax2.set_ylabel('Sales Revenue ($)', color='#94a3b8', fontsize=10)
    ax2.tick_params(colors='#94a3b8')
    ax2.grid(True, linestyle='--', alpha=0.2, color='#64748b')
    ax2.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#f8fafc')
    
    path2 = os.path.join(output_dir, 'actual_vs_predicted.png')
    fig2.savefig(path2, bbox_inches='tight', dpi=130, facecolor='#0f172a')
    charts['actual_vs_predicted'] = {
        'path': path2,
        'base64': fig_to_base64(fig2)
    }
    
    # -------------------------------------------------------------
    # Chart 3: Future Forecast
    # -------------------------------------------------------------
    fig3, ax3 = plt.subplots(figsize=(10, 4.5), facecolor='#0f172a')
    ax3.set_facecolor('#1e293b')
    
    hist_tail = daily_df.tail(60).copy() # Last 60 days history for clear visual context
    hist_dates = pd.to_datetime(hist_tail['Date'])
    hist_sales = hist_tail['Sales']
    
    fut_dates = pd.to_datetime(future_df['Date'])
    fut_sales = future_df['Forecasted_Sales']
    
    ax3.plot(hist_dates, hist_sales, color='#38bdf8', linewidth=2.0, label='Recent Historical Sales')
    ax3.plot(fut_dates, fut_sales, color='#10b981', linewidth=2.2, linestyle='--', label=f'Future Sales Forecast ({len(future_df)} Days)')
    
    # Connect history tail to forecast head
    ax3.plot([hist_dates.iloc[-1], fut_dates.iloc[0]], [hist_sales.iloc[-1], fut_sales.iloc[0]], color='#10b981', linestyle='--')
    
    ax3.axvline(x=hist_dates.iloc[-1], color='#f43f5e', linestyle=':', label='Forecast Start Cutoff')
    
    ax3.set_title(f'Future Sales Forecast ({len(future_df)} Days Out)', color='#f8fafc', fontsize=14, pad=12, fontweight='bold')
    ax3.set_xlabel('Date', color='#94a3b8', fontsize=10)
    ax3.set_ylabel('Sales Revenue ($)', color='#94a3b8', fontsize=10)
    ax3.tick_params(colors='#94a3b8')
    ax3.grid(True, linestyle='--', alpha=0.2, color='#64748b')
    ax3.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#f8fafc')
    
    path3 = os.path.join(output_dir, 'future_forecast.png')
    fig3.savefig(path3, bbox_inches='tight', dpi=130, facecolor='#0f172a')
    charts['future_forecast'] = {
        'path': path3,
        'base64': fig_to_base64(fig3)
    }
    
    # -------------------------------------------------------------
    # Chart 4: Model Comparison (MAE, RMSE, R2)
    # -------------------------------------------------------------
    fig4, (ax4_1, ax4_2) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor='#0f172a')
    ax4_1.set_facecolor('#1e293b')
    ax4_2.set_facecolor('#1e293b')
    
    metrics = test_results['metrics']
    lr_m = metrics['linear_regression']
    dt_m = metrics['decision_tree']
    
    models = ['Linear Reg', 'Decision Tree']
    mae_vals = [lr_m['mae'], dt_m['mae']]
    rmse_vals = [lr_m['rmse'], dt_m['rmse']]
    r2_vals = [lr_m['r2'], dt_m['r2']]
    
    x = np.arange(len(models))
    width = 0.35
    
    rects1 = ax4_1.bar(x - width/2, mae_vals, width, label='MAE', color='#38bdf8')
    rects2 = ax4_1.bar(x + width/2, rmse_vals, width, label='RMSE', color='#f43f5e')
    
    ax4_1.set_title('Error Metrics (Lower is Better)', color='#f8fafc', fontsize=12, fontweight='bold')
    ax4_1.set_xticks(x)
    ax4_1.set_xticklabels(models, color='#f8fafc')
    ax4_1.tick_params(colors='#94a3b8')
    ax4_1.grid(True, linestyle='--', alpha=0.2, color='#64748b')
    ax4_1.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#f8fafc')
    
    # Add values on top of bars
    ax4_1.bar_label(rects1, fmt='%.1f', padding=3, color='#94a3b8')
    ax4_1.bar_label(rects2, fmt='%.1f', padding=3, color='#94a3b8')
    
    # R2 Bar Chart
    bars_r2 = ax4_2.bar(models, r2_vals, color=['#38bdf8' if r2_vals[0] >= r2_vals[1] else '#94a3b8',
                                                '#a855f7' if r2_vals[1] > r2_vals[0] else '#94a3b8'], width=0.4)
    ax4_2.set_title('R² Score (Higher is Better)', color='#f8fafc', fontsize=12, fontweight='bold')
    ax4_2.tick_params(colors='#94a3b8')
    ax4_2.set_ylim(-0.1, 1.1)
    ax4_2.grid(True, linestyle='--', alpha=0.2, color='#64748b')
    ax4_2.bar_label(bars_r2, fmt='%.3f', padding=3, color='#f8fafc')
    
    fig4.suptitle('Model Evaluation Comparison', color='#f8fafc', fontsize=14, fontweight='bold')
    
    path4 = os.path.join(output_dir, 'model_comparison.png')
    fig4.savefig(path4, bbox_inches='tight', dpi=130, facecolor='#0f172a')
    charts['model_comparison'] = {
        'path': path4,
        'base64': fig_to_base64(fig4)
    }
    
    return charts

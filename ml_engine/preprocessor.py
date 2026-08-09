import pandas as pd
import numpy as np

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw input sales dataframe.
    - Standardize column names (Date, Sales, etc.)
    - Convert Date column to datetime format
    - Sort chronologically
    - Handle missing values and duplicate dates by aggregating daily sales
    """
    df = df.copy()
    
    # Map header variations to standardized column names
    col_map = {}
    for col in df.columns:
        c_lower = col.strip().lower()
        if c_lower in ['date', 'datetime', 'timestamp', 'transaction_date']:
            col_map[col] = 'Date'
        elif c_lower in ['sales', 'revenue', 'amount', 'total_sales', 'total']:
            col_map[col] = 'Sales'
        elif c_lower in ['quantity', 'qty', 'units', 'volume']:
            col_map[col] = 'Quantity'
        elif c_lower in ['unitprice', 'price', 'unit_price']:
            col_map[col] = 'UnitPrice'
        elif c_lower in ['category', 'product_category', 'type']:
            col_map[col] = 'Category'
        elif c_lower in ['customerid', 'customer_id', 'cust_id', 'client_id']:
            col_map[col] = 'CustomerID'
            
    df = df.rename(columns=col_map)
    
    if 'Date' not in df.columns:
        raise ValueError("Missing required column 'Date' in CSV data.")
        
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date'])
    
    if 'Sales' not in df.columns:
        if 'Quantity' in df.columns and 'UnitPrice' in df.columns:
            df['Sales'] = df['Quantity'] * df['UnitPrice']
        else:
            raise ValueError("CSV must contain a 'Sales' column or both 'Quantity' and 'UnitPrice' columns.")
            
    df['Sales'] = pd.to_numeric(df['Sales'], errors='coerce')
    df = df.dropna(subset=['Sales'])
    df = df[df['Sales'] >= 0] # Non-negative sales
    
    # Sort chronologically
    df = df.sort_values(by='Date').reset_index(drop=True)
    
    return df


def aggregate_daily_sales(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group transactions by daily date frequency to create a clean daily time series.
    """
    daily_df = df.groupby('Date', as_index=False).agg({
        'Sales': 'sum'
    }).sort_values(by='Date').reset_index(drop=True)
    
    # Fill missing dates in the sequence with 0 or forward fill to ensure continuous time grid
    full_date_range = pd.date_range(start=daily_df['Date'].min(), end=daily_df['Date'].max(), freq='D')
    daily_df = daily_df.set_index('Date').reindex(full_date_range).rename_axis('Date').reset_index()
    daily_df['Sales'] = daily_df['Sales'].fillna(0.0)
    
    return daily_df


def create_features(daily_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Generate date-based, lag, and rolling window features for regression modeling.
    Returns feature dataframe and list of feature column names.
    """
    df = daily_df.copy()
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Date breakdown features
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df['Quarter'] = df['Date'].dt.quarter
    df['Is_Weekend'] = df['DayOfWeek'].isin([5, 6]).astype(int)
    df['Is_Month_Start'] = df['Date'].dt.is_month_start.astype(int)
    df['Is_Month_End'] = df['Date'].dt.is_month_end.astype(int)
    df['DayOfYear'] = df['Date'].dt.dayofyear
    
    # Lag features (previous 1 day, 7 days, 30 days)
    df['Sales_Lag_1'] = df['Sales'].shift(1)
    df['Sales_Lag_7'] = df['Sales'].shift(7)
    df['Sales_Lag_30'] = df['Sales'].shift(30)
    
    # Rolling statistics
    df['Rolling_Mean_7'] = df['Sales'].shift(1).rolling(window=7, min_periods=1).mean()
    df['Rolling_Mean_30'] = df['Sales'].shift(1).rolling(window=30, min_periods=1).mean()
    df['Rolling_Std_7'] = df['Sales'].shift(1).rolling(window=7, min_periods=1).std().fillna(0)
    
    feature_cols = [
        'Year', 'Month', 'Day', 'DayOfWeek', 'Quarter', 
        'Is_Weekend', 'Is_Month_Start', 'Is_Month_End', 'DayOfYear',
        'Sales_Lag_1', 'Sales_Lag_7', 'Sales_Lag_30',
        'Rolling_Mean_7', 'Rolling_Mean_30', 'Rolling_Std_7'
    ]
    
    # Drop initial rows where lag features are NaN (e.g. first 30 rows)
    clean_feature_df = df.dropna(subset=feature_cols).reset_index(drop=True)
    
    return clean_feature_df, feature_cols

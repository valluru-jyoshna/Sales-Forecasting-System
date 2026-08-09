import pandas as pd
import numpy as np
import os

def generate_sample_sales_csv(file_path="sample_sales_data.csv", days=730):
    np.random.seed(42)
    date_range = pd.date_range(start="2024-01-01", periods=days, freq="D")
    
    categories = ["Electronics", "Fashion", "Home & Living", "Beauty", "Sports"]
    customer_ids = [f"CUST-{1000 + i}" for i in range(1, 101)]
    
    rows = []
    base_trend = 500.0
    
    for i, date in enumerate(date_range):
        # Trend component
        trend = base_trend + (i * 0.75)
        # Seasonality component (monthly/yearly)
        seasonality = 150 * np.sin(2 * np.pi * date.dayofyear / 365.25)
        # Weekly seasonality (higher sales on weekends)
        weekend_boost = 100 if date.dayofweek in [5, 6] else 0
        # Random noise
        noise = np.random.normal(0, 40)
        
        daily_sales = max(50.0, trend + seasonality + weekend_boost + noise)
        
        # Split daily sales into multiple transaction entries for realism
        num_transactions = np.random.randint(2, 6)
        remaining_sales = daily_sales
        
        for t in range(num_transactions):
            cat = np.random.choice(categories)
            cust = np.random.choice(customer_ids)
            
            if t == num_transactions - 1:
                tx_sales = max(10.0, remaining_sales)
            else:
                tx_sales = max(10.0, remaining_sales * np.random.uniform(0.2, 0.5))
                remaining_sales -= tx_sales
                
            unit_price = round(float(np.random.uniform(15, 250)), 2)
            quantity = max(1, int(round(tx_sales / unit_price)))
            actual_sales = round(quantity * unit_price, 2)
            
            rows.append({
                "Date": date.strftime("%Y-%m-%d"),
                "Sales": actual_sales,
                "Quantity": quantity,
                "UnitPrice": unit_price,
                "Category": cat,
                "CustomerID": cust
            })

    df = pd.DataFrame(rows)
    df.to_csv(file_path, index=False)
    print(f"Successfully generated {len(df)} sales records across {days} days to '{file_path}'.")
    return df

if __name__ == "__main__":
    generate_sample_sales_csv()

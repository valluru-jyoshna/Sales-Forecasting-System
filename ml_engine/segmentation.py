import os
import io
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from .visualizer import fig_to_base64

def perform_segmentation(raw_df: pd.DataFrame, n_clusters: int = 3, output_dir: str = 'media/generated_charts') -> dict:
    """
    Perform Customer RFM (Recency, Frequency, Monetary) Segmentation using K-Means clustering.
    Completely decoupled from time-series forecasting.
    """
    os.makedirs(output_dir, exist_ok=True)
    df = raw_df.copy()
    
    # Verify required columns for customer segmentation
    if 'CustomerID' not in df.columns or 'Date' not in df.columns or 'Sales' not in df.columns:
        return {
            'status': 'error',
            'message': 'Data lacks CustomerID, Date, or Sales columns required for RFM K-Means Segmentation.'
        }
        
    df['Date'] = pd.to_datetime(df['Date'])
    max_date = df['Date'].max() + pd.Timedelta(days=1)
    
    # Calculate RFM per Customer
    rfm = df.groupby('CustomerID').agg({
        'Date': lambda x: (max_date - x.max()).days, # Recency
        'CustomerID': 'count',                       # Frequency
        'Sales': 'sum'                               # Monetary
    }).rename(columns={
        'Date': 'Recency',
        'CustomerID': 'Frequency',
        'Sales': 'Monetary'
    }).reset_index()
    
    if len(rfm) < n_clusters:
        n_clusters = max(1, len(rfm))
        
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm[['Recency', 'Frequency', 'Monetary']])
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)
    
    # Calculate summary per cluster
    cluster_summary = rfm.groupby('Cluster').agg({
        'CustomerID': 'count',
        'Recency': 'mean',
        'Frequency': 'mean',
        'Monetary': 'mean'
    }).rename(columns={'CustomerID': 'Customer_Count'}).reset_index()
    
    # Name clusters based on Monetary value rank
    monetary_rank = cluster_summary.sort_values('Monetary', ascending=False)['Cluster'].tolist()
    cluster_names = {}
    names = ['High-Value VIPs', 'Regular Loyalists', 'At-Risk / Low Volume']
    for idx, cluster_id in enumerate(monetary_rank):
        cluster_names[cluster_id] = names[idx] if idx < len(names) else f'Segment {cluster_id + 1}'
        
    rfm['Segment'] = rfm['Cluster'].map(cluster_names)
    cluster_summary['Segment'] = cluster_summary['Cluster'].map(cluster_names)
    
    # Round summary stats for display
    cluster_summary['Recency'] = cluster_summary['Recency'].round(1)
    cluster_summary['Frequency'] = cluster_summary['Frequency'].round(1)
    cluster_summary['Monetary'] = cluster_summary['Monetary'].round(2)
    
    # Matplotlib Visualization
    fig, ax = plt.subplots(figsize=(9, 4.5), facecolor='#0f172a')
    ax.set_facecolor('#1e293b')
    
    colors = ['#10b981', '#38bdf8', '#f43f5e', '#a855f7', '#f59e0b']
    
    for cluster_id in range(n_clusters):
        sub = rfm[rfm['Cluster'] == cluster_id]
        ax.scatter(sub['Frequency'], sub['Monetary'], 
                   s=sub['Recency'].apply(lambda r: max(20, 150 - r * 0.3)),
                   color=colors[cluster_id % len(colors)],
                   alpha=0.75, edgecolors='none',
                   label=cluster_names.get(cluster_id, f'Cluster {cluster_id}'))
                   
    ax.set_title('Customer Segmentation (K-Means Clustering: Frequency vs Monetary)', color='#f8fafc', fontsize=13, pad=12, fontweight='bold')
    ax.set_xlabel('Purchase Frequency (Transaction Count)', color='#94a3b8', fontsize=10)
    ax.set_ylabel('Monetary Value ($ Total Revenue)', color='#94a3b8', fontsize=10)
    ax.tick_params(colors='#94a3b8')
    ax.grid(True, linestyle='--', alpha=0.2, color='#64748b')
    ax.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#f8fafc')
    
    chart_path = os.path.join(output_dir, 'customer_segmentation.png')
    fig.savefig(chart_path, bbox_inches='tight', dpi=130, facecolor='#0f172a')
    chart_base64 = fig_to_base64(fig)
    
    return {
        'status': 'success',
        'n_clusters': n_clusters,
        'cluster_summary': cluster_summary.to_dict(orient='records'),
        'customer_segments': rfm[['CustomerID', 'Recency', 'Frequency', 'Monetary', 'Segment']].head(50).to_dict(orient='records'),
        'chart_path': chart_path,
        'chart_base64': chart_base64
    }

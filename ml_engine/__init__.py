"""
ML Engine Package for Sales Forecasting System
Contains decoupled modules for preprocessing, training, forecasting, visualizer, and segmentation.
"""

from .preprocessor import clean_data, create_features
from .model_trainer import train_and_evaluate
from .forecaster import generate_future_forecast
from .visualizer import generate_all_charts
from .segmentation import perform_segmentation

__all__ = [
    'clean_data',
    'create_features',
    'train_and_evaluate',
    'generate_future_forecast',
    'generate_all_charts',
    'perform_segmentation'
]

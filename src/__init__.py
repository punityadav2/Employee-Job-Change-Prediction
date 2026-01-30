"""
Package initialization for HR Analytics src module
"""

__version__ = '1.0.0'
__author__ = 'Your Name'

# Import main functions for easy access
from .data_loader import load_train_data, load_test_data, get_data_info
from .preprocessing import handle_missing_values, encode_categorical, split_features_target
from .feature_engineering import create_all_features
from .utils import set_plot_style, log_message

__all__ = [
    'load_train_data',
    'load_test_data',
    'get_data_info',
    'handle_missing_values',
    'encode_categorical',
    'split_features_target',
    'create_all_features',
    'set_plot_style',
    'log_message'
]

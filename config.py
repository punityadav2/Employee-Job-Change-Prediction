"""
Configuration file for HR Analytics project
Contains all hyperparameters, paths, and settings
"""

import os

# ============================================================================
# PATHS
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')
REPORTS_DIR = os.path.join(OUTPUT_DIR, 'reports')

# Data files
TRAIN_FILE = os.path.join(RAW_DATA_DIR, 'aug_train.csv')
TEST_FILE = os.path.join(RAW_DATA_DIR, 'aug_test.csv')
SUBMISSION_FILE = os.path.join(RAW_DATA_DIR, 'sample_submission.csv')

# ============================================================================
# MODEL PARAMETERS
# ============================================================================
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================
# Experience bins for categorization
EXPERIENCE_BINS = [0, 1, 5, 10, 15, 20, 100]
EXPERIENCE_LABELS = ['<1', '1-5', '5-10', '10-15', '15-20', '>20']

# Training hours bins
TRAINING_BINS = [0, 50, 100, 150, 200, 400]
TRAINING_LABELS = ['Low', 'Medium', 'High', 'Very High', 'Extreme']

# ============================================================================
# PREPROCESSING
# ============================================================================
# Columns to drop
DROP_COLUMNS = ['enrollee_id']

# Target column
TARGET_COLUMN = 'target'

# Categorical columns
CATEGORICAL_COLUMNS = [
    'city', 'gender', 'relevent_experience', 'enrolled_university',
    'education_level', 'major_discipline', 'company_size', 
    'company_type', 'last_new_job'
]

# Numerical columns
NUMERICAL_COLUMNS = ['city_development_index', 'training_hours']

# ============================================================================
# MODEL HYPERPARAMETERS
# ============================================================================

# Logistic Regression
LOGISTIC_PARAMS = {
    'max_iter': 1000,
    'random_state': RANDOM_STATE,
    'class_weight': 'balanced'
}

# Random Forest
RF_PARAMS = {
    'n_estimators': 100,
    'max_depth': 10,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'random_state': RANDOM_STATE,
    'class_weight': 'balanced',
    'n_jobs': -1
}

# XGBoost
XGB_PARAMS = {
    'n_estimators': 100,
    'max_depth': 6,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': RANDOM_STATE,
    'eval_metric': 'logloss'
}

# ============================================================================
# VISUALIZATION
# ============================================================================
FIGURE_SIZE = (10, 6)
PLOT_STYLE = 'seaborn-v0_8-darkgrid'
COLOR_PALETTE = 'Set2'

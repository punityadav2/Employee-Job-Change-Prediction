"""
Model training functions for HR Analytics project
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import xgboost as xgb
import joblib
import config
import os


def train_logistic_regression(X_train, y_train, params=None):
    """
    Train Logistic Regression model
    
    Args:
        X_train (pd.DataFrame): Training features
        y_train (pd.Series): Training target
        params (dict): Model parameters
        
    Returns:
        model: Trained model
    """
    if params is None:
        params = config.LOGISTIC_PARAMS
    
    print("\nTraining Logistic Regression...")
    model = LogisticRegression(**params)
    model.fit(X_train, y_train)
    
    # Cross-validation score
    cv_scores = cross_val_score(model, X_train, y_train, cv=config.CV_FOLDS, scoring='roc_auc')
    print(f"✓ Logistic Regression trained")
    print(f"  CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    return model


def train_random_forest(X_train, y_train, params=None):
    """
    Train Random Forest model
    
    Args:
        X_train (pd.DataFrame): Training features
        y_train (pd.Series): Training target
        params (dict): Model parameters
        
    Returns:
        model: Trained model
    """
    if params is None:
        params = config.RF_PARAMS
    
    print("\nTraining Random Forest...")
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    
    # Cross-validation score
    cv_scores = cross_val_score(model, X_train, y_train, cv=config.CV_FOLDS, scoring='roc_auc')
    print(f"✓ Random Forest trained")
    print(f"  CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    return model


def train_xgboost(X_train, y_train, params=None):
    """
    Train XGBoost model
    
    Args:
        X_train (pd.DataFrame): Training features
        y_train (pd.Series): Training target
        params (dict): Model parameters
        
    Returns:
        model: Trained model
    """
    if params is None:
        params = config.XGB_PARAMS
    
    print("\nTraining XGBoost...")
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train)
    
    # Cross-validation score
    cv_scores = cross_val_score(model, X_train, y_train, cv=config.CV_FOLDS, scoring='roc_auc')
    print(f"✓ XGBoost trained")
    print(f"  CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    return model


def train_multiple_models(X_train, y_train):
    """
    Train multiple models and return all
    
    Args:
        X_train (pd.DataFrame): Training features
        y_train (pd.Series): Training target
        
    Returns:
        dict: Dictionary of trained models
    """
    print("\n" + "="*70)
    print("TRAINING MULTIPLE MODELS")
    print("="*70)
    
    models = {}
    
    models['logistic_regression'] = train_logistic_regression(X_train, y_train)
    models['random_forest'] = train_random_forest(X_train, y_train)
    models['xgboost'] = train_xgboost(X_train, y_train)
    
    print(f"\n✓ Trained {len(models)} models successfully")
    
    return models


def save_model(model, filename, model_dir=None):
    """
    Save trained model to file
    
    Args:
        model: Trained model
        filename (str): Filename to save model
        model_dir (str): Directory to save model
    """
    if model_dir is None:
        model_dir = config.MODEL_DIR
    
    os.makedirs(model_dir, exist_ok=True)
    filepath = os.path.join(model_dir, filename)
    
    joblib.dump(model, filepath)
    print(f"✓ Model saved to {filepath}")


def load_model(filename, model_dir=None):
    """
    Load trained model from file
    
    Args:
        filename (str): Filename of saved model
        model_dir (str): Directory containing model
        
    Returns:
        model: Loaded model
    """
    if model_dir is None:
        model_dir = config.MODEL_DIR
    
    filepath = os.path.join(model_dir, filename)
    
    if not os.path.exists(filepath):
        print(f"✗ Error: Model file not found at {filepath}")
        return None
    
    model = joblib.load(filepath)
    print(f"✓ Model loaded from {filepath}")
    
    return model


if __name__ == "__main__":
    # Test model training
    from data_loader import load_train_data
    from preprocessing import handle_missing_values, encode_categorical, split_features_target, create_train_test_split
    
    print("Testing model_training module...")
    df = load_train_data()
    
    if df is not None:
        df = handle_missing_values(df)
        df, _ = encode_categorical(df)
        X, y = split_features_target(df)
        X_train, X_test, y_train, y_test = create_train_test_split(X, y)
        
        model = train_logistic_regression(X_train, y_train)
        save_model(model, 'test_model.pkl')
        loaded_model = load_model('test_model.pkl')
        
        print("\n✓ Model training module tested successfully")

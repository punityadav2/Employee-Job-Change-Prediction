"""
Data preprocessing functions for HR Analytics project
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import config


def handle_missing_values(df, strategy='mode'):
    """
    Handle missing values in the dataset
    
    Args:
        df (pd.DataFrame): Input dataframe
        strategy (str): Imputation strategy ('mode', 'median', 'drop')
        
    Returns:
        pd.DataFrame: Dataframe with missing values handled
    """
    df = df.copy()
    
    print("\nHandling missing values...")
    print(f"Strategy: {strategy}")
    
    # Get categorical and numerical columns
    cat_cols = df.select_dtypes(include=['object']).columns
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    
    # Remove target from numerical if present
    if config.TARGET_COLUMN in num_cols:
        num_cols = num_cols.drop(config.TARGET_COLUMN)
    
    if strategy == 'mode':
        # Fill categorical with mode
        for col in cat_cols:
            if df[col].isnull().any():
                mode_value = df[col].mode()[0] if not df[col].mode().empty else 'Unknown'
                df[col].fillna(mode_value, inplace=True)
                print(f"  ✓ Filled {col} with mode: {mode_value}")
        
        # Fill numerical with median
        for col in num_cols:
            if df[col].isnull().any():
                median_value = df[col].median()
                df[col].fillna(median_value, inplace=True)
                print(f"  ✓ Filled {col} with median: {median_value:.2f}")
    
    elif strategy == 'drop':
        initial_rows = len(df)
        df = df.dropna()
        print(f"  ✓ Dropped {initial_rows - len(df)} rows with missing values")
    
    remaining_nulls = df.isnull().sum().sum()
    print(f"\n✓ Missing values handled. Remaining nulls: {remaining_nulls}")
    
    return df


def encode_categorical(df, method='label', fit=True, encoders=None):
    """
    Encode categorical variables
    
    Args:
        df (pd.DataFrame): Input dataframe
        method (str): Encoding method ('label' or 'onehot')
        fit (bool): Whether to fit encoders or use existing ones
        encoders (dict): Pre-fitted encoders (for test data)
        
    Returns:
        tuple: (encoded dataframe, encoders dict)
    """
    df = df.copy()
    
    if encoders is None:
        encoders = {}
    
    # Get both 'object' and 'category' dtype columns
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    print(f"\nEncoding {len(cat_cols)} categorical columns using {method} encoding...")
    
    if method == 'label':
        for col in cat_cols:
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                encoders[col] = le
            else:
                if col in encoders:
                    # Handle unseen categories
                    le = encoders[col]
                    df[col] = df[col].apply(lambda x: le.transform([str(x)])[0] 
                                           if str(x) in le.classes_ else -1)
                else:
                    print(f"  ⚠ Warning: No encoder found for {col}")
            
            print(f"  ✓ Encoded {col}")
    
    elif method == 'onehot':
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
        print(f"  ✓ Created {len(df.columns) - len(cat_cols)} dummy variables")
    
    return df, encoders


def split_features_target(df, target_col=None):
    """
    Split dataframe into features and target
    
    Args:
        df (pd.DataFrame): Input dataframe
        target_col (str): Target column name
        
    Returns:
        tuple: (X, y) features and target
    """
    if target_col is None:
        target_col = config.TARGET_COLUMN
    
    if target_col not in df.columns:
        print(f"⚠ Warning: Target column '{target_col}' not found. Returning features only.")
        X = df.drop(columns=config.DROP_COLUMNS, errors='ignore')
        return X, None
    
    X = df.drop(columns=[target_col] + config.DROP_COLUMNS, errors='ignore')
    y = df[target_col]
    
    print(f"\n✓ Split data: X shape {X.shape}, y shape {y.shape}")
    print(f"  Features: {X.shape[1]}")
    print(f"  Samples: {X.shape[0]}")
    
    return X, y


def scale_features(X_train, X_test=None, numerical_cols=None):
    """
    Scale numerical features using StandardScaler
    
    Args:
        X_train (pd.DataFrame): Training features
        X_test (pd.DataFrame): Test features (optional)
        numerical_cols (list): List of numerical columns to scale
        
    Returns:
        tuple: (scaled X_train, scaled X_test, scaler)
    """
    if numerical_cols is None:
        numerical_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    scaler = StandardScaler()
    
    X_train_scaled = X_train.copy()
    X_train_scaled[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    
    print(f"\n✓ Scaled {len(numerical_cols)} numerical features")
    
    if X_test is not None:
        X_test_scaled = X_test.copy()
        X_test_scaled[numerical_cols] = scaler.transform(X_test[numerical_cols])
        return X_train_scaled, X_test_scaled, scaler
    
    return X_train_scaled, None, scaler


def create_train_test_split(X, y, test_size=None, random_state=None):
    """
    Split data into training and testing sets
    
    Args:
        X (pd.DataFrame): Features
        y (pd.Series): Target
        test_size (float): Test set proportion
        random_state (int): Random seed
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    if test_size is None:
        test_size = config.TEST_SIZE
    if random_state is None:
        random_state = config.RANDOM_STATE
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"\n✓ Train-test split complete:")
    print(f"  Training set: {X_train.shape[0]} samples")
    print(f"  Test set: {X_test.shape[0]} samples")
    print(f"  Test size: {test_size*100:.0f}%")
    
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Test preprocessing functions
    from data_loader import load_train_data
    
    print("Testing preprocessing module...")
    df = load_train_data()
    
    if df is not None:
        df_clean = handle_missing_values(df)
        df_encoded, encoders = encode_categorical(df_clean)
        X, y = split_features_target(df_encoded)
        print("\n✓ All preprocessing functions tested successfully")

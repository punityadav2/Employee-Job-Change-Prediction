"""
HR Analytics Project
Data loading and initial validation functions
"""

import pandas as pd
import config


def load_train_data():
    """
    Load training data from CSV file
    
    Returns:
        pd.DataFrame: Training dataset
    """
    try:
        df = pd.read_csv(config.TRAIN_FILE)
        print(f"✓ Training data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except FileNotFoundError:
        print(f"✗ Error: Training file not found at {config.TRAIN_FILE}")
        return None


def load_test_data():
    """
    Load test data from CSV file
    
    Returns:
        pd.DataFrame: Test dataset
    """
    try:
        df = pd.read_csv(config.TEST_FILE)
        print(f"✓ Test data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except FileNotFoundError:
        print(f"✗ Error: Test file not found at {config.TEST_FILE}")
        return None


def get_data_info(df):
    """
    Display comprehensive information about the dataset
    
    Args:
        df (pd.DataFrame): Input dataframe
    """
    print("\n" + "="*70)
    print("DATASET INFORMATION")
    print("="*70)
    
    print(f"\nShape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    print("\n" + "-"*70)
    print("COLUMN DETAILS")
    print("-"*70)
    df.info()
    
    print("\n" + "-"*70)
    print("MISSING VALUES")
    print("-"*70)
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing Count': missing,
        'Percentage': missing_pct
    })
    print(missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False))
    
    print("\n" + "-"*70)
    print("UNIQUE VALUES PER COLUMN")
    print("-"*70)
    unique_counts = df.nunique().sort_values(ascending=False)
    print(unique_counts)
    
    print("\n" + "-"*70)
    print("NUMERICAL STATISTICS")
    print("-"*70)
    print(df.describe().T)


def check_duplicates(df):
    """
    Check for duplicate rows in the dataset
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        int: Number of duplicate rows
    """
    duplicates = df.duplicated().sum()
    print(f"\nDuplicate rows: {duplicates}")
    
    if duplicates > 0:
        print(f"⚠ Warning: Found {duplicates} duplicate rows ({duplicates/len(df)*100:.2f}%)")
    else:
        print("✓ No duplicate rows found")
    
    return duplicates


def get_column_types(df):
    """
    Categorize columns by data type
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        dict: Dictionary with categorical and numerical column lists
    """
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    # Remove target and ID columns
    if config.TARGET_COLUMN in numerical_cols:
        numerical_cols.remove(config.TARGET_COLUMN)
    if 'enrollee_id' in numerical_cols:
        numerical_cols.remove('enrollee_id')
    
    print("\n" + "-"*70)
    print("COLUMN TYPES")
    print("-"*70)
    print(f"Numerical columns ({len(numerical_cols)}): {numerical_cols}")
    print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")
    
    return {
        'numerical': numerical_cols,
        'categorical': categorical_cols
    }


if __name__ == "__main__":
    # Test the functions
    print("Testing data_loader module...")
    df_train = load_train_data()
    
    if df_train is not None:
        get_data_info(df_train)
        check_duplicates(df_train)
        get_column_types(df_train)

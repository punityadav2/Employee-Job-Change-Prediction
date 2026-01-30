"""
Feature engineering functions for HR Analytics project
"""

import pandas as pd
import numpy as np
import config


def create_experience_bins(df, col='experience'):
    """
    Create binned experience categories
    
    Args:
        df (pd.DataFrame): Input dataframe
        col (str): Experience column name
        
    Returns:
        pd.DataFrame: Dataframe with new experience_category column
    """
    df = df.copy()
    
    # Convert experience to numeric (handle <1, >20 etc.)
    def convert_experience(x):
        if pd.isna(x):
            return np.nan
        x = str(x)
        if '<1' in x:
            return 0
        elif '>20' in x or '20' in x:
            return 21
        else:
            try:
                return int(x)
            except:
                return np.nan
    
    df['experience_numeric'] = df[col].apply(convert_experience)
    
    # Create bins
    df['experience_category'] = pd.cut(
        df['experience_numeric'],
        bins=config.EXPERIENCE_BINS,
        labels=config.EXPERIENCE_LABELS,
        include_lowest=True
    )
    
    print(f"✓ Created experience_category feature")
    print(f"  Distribution:\n{df['experience_category'].value_counts().sort_index()}")
    
    return df


def create_training_bins(df, col='training_hours'):
    """
    Create binned training hours categories
    
    Args:
        df (pd.DataFrame): Input dataframe
        col (str): Training hours column name
        
    Returns:
        pd.DataFrame: Dataframe with new training_category column
    """
    df = df.copy()
    
    df['training_category'] = pd.cut(
        df[col],
        bins=config.TRAINING_BINS,
        labels=config.TRAINING_LABELS,
        include_lowest=True
    )
    
    print(f"✓ Created training_category feature")
    print(f"  Distribution:\n{df['training_category'].value_counts().sort_index()}")
    
    return df


def create_city_features(df):
    """
    Create city-based features
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with new city features
    """
    df = df.copy()
    
    # City development level
    df['city_dev_level'] = pd.cut(
        df['city_development_index'],
        bins=[0, 0.7, 0.85, 1.0],
        labels=['Low', 'Medium', 'High']
    )
    
    # Is metro city (high development)
    df['is_metro'] = (df['city_development_index'] >= 0.9).astype(int)
    
    print(f"✓ Created city-based features:")
    print(f"  - city_dev_level")
    print(f"  - is_metro")
    
    return df


def create_experience_features(df):
    """
    Create experience-related features
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with new experience features
    """
    df = df.copy()
    
    # Has relevant experience (binary)
    df['has_relevant_exp'] = (df['relevent_experience'] == 'Has relevent experience').astype(int)
    
    # Job stability (years since last job)
    def convert_last_job(x):
        if pd.isna(x):
            return np.nan
        x = str(x)
        if 'never' in x.lower():
            return 0
        elif '>4' in x:
            return 5
        else:
            try:
                return int(x)
            except:
                return np.nan
    
    df['last_job_years'] = df['last_new_job'].apply(convert_last_job)
    
    # Job hopper (changed jobs frequently)
    df['is_job_hopper'] = (df['last_job_years'] <= 1).astype(int)
    
    print(f"✓ Created experience-related features:")
    print(f"  - has_relevant_exp")
    print(f"  - last_job_years")
    print(f"  - is_job_hopper")
    
    return df


def create_education_features(df):
    """
    Create education-related features
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with new education features
    """
    df = df.copy()
    
    # Is STEM graduate
    df['is_stem'] = (df['major_discipline'] == 'STEM').astype(int)
    
    # Currently enrolled
    df['is_enrolled'] = (~df['enrolled_university'].isin(['no_enrollment', 'nan'])).astype(int)
    
    # Education level numeric
    education_order = {
        'Primary School': 1,
        'High School': 2,
        'Graduate': 3,
        'Masters': 4,
        'Phd': 5
    }
    df['education_numeric'] = df['education_level'].map(education_order)
    
    print(f"✓ Created education-related features:")
    print(f"  - is_stem")
    print(f"  - is_enrolled")
    print(f"  - education_numeric")
    
    return df


def create_company_features(df):
    """
    Create company-related features
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with new company features
    """
    df = df.copy()
    
    # Company size numeric
    size_order = {
        '<10': 1,
        '10/49': 2,
        '50-99': 3,
        '100-500': 4,
        '500-999': 5,
        '1000-4999': 6,
        '5000-9999': 7,
        '10000+': 8
    }
    df['company_size_numeric'] = df['company_size'].map(size_order)
    
    # Is large company
    df['is_large_company'] = (df['company_size_numeric'] >= 6).astype(int)
    
    # Is private sector
    df['is_private'] = (df['company_type'] == 'Pvt Ltd').astype(int)
    
    print(f"✓ Created company-related features:")
    print(f"  - company_size_numeric")
    print(f"  - is_large_company")
    print(f"  - is_private")
    
    return df


def create_all_features(df):
    """
    Create all engineered features
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with all new features
    """
    print("\n" + "="*70)
    print("FEATURE ENGINEERING")
    print("="*70 + "\n")
    
    df = create_experience_bins(df)
    df = create_training_bins(df)
    df = create_city_features(df)
    df = create_experience_features(df)
    df = create_education_features(df)
    df = create_company_features(df)
    
    print(f"\n✓ Feature engineering complete!")
    print(f"  Total features: {df.shape[1]}")
    
    return df


if __name__ == "__main__":
    # Test feature engineering
    from data_loader import load_train_data
    from preprocessing import handle_missing_values
    
    print("Testing feature_engineering module...")
    df = load_train_data()
    
    if df is not None:
        df = handle_missing_values(df)
        df = create_all_features(df)
        print("\n✓ All feature engineering functions tested successfully")

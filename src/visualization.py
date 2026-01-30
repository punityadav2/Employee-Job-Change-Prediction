"""
Visualization functions for HR Analytics project
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from src.utils import set_plot_style
import config
import os


def plot_target_distribution(y, title="Target Distribution", save_path=None):
    """
    Plot target variable distribution
    
    Args:
        y (pd.Series): Target variable
        title (str): Plot title
        save_path (str): Path to save figure
    """
    set_plot_style()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Count plot
    counts = y.value_counts()
    ax1.bar(counts.index, counts.values, color=['#2ecc71', '#e74c3c'])
    ax1.set_xlabel('Target')
    ax1.set_ylabel('Count')
    ax1.set_title('Target Counts')
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(['Not Looking (0)', 'Looking (1)'])
    
    # Add value labels
    for i, v in enumerate(counts.values):
        ax1.text(i, v + 100, str(v), ha='center', va='bottom', fontweight='bold')
    
    # Percentage plot
    percentages = y.value_counts(normalize=True) * 100
    ax2.pie(percentages.values, labels=['Not Looking (0)', 'Looking (1)'], 
            autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'], startangle=90)
    ax2.set_title('Target Percentage')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved plot to {save_path}")
    
    plt.show()


def plot_categorical_distribution(df, columns, target_col='target', ncols=3, save_path=None):
    """
    Plot distribution of categorical variables
    
    Args:
        df (pd.DataFrame): Input dataframe
        columns (list): List of categorical columns to plot
        target_col (str): Target column name
        ncols (int): Number of columns in subplot grid
        save_path (str): Path to save figure
    """
    set_plot_style()
    
    nrows = (len(columns) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols*5, nrows*4))
    axes = axes.flatten() if len(columns) > 1 else [axes]
    
    for idx, col in enumerate(columns):
        if idx < len(axes):
            value_counts = df[col].value_counts().head(10)
            axes[idx].barh(range(len(value_counts)), value_counts.values)
            axes[idx].set_yticks(range(len(value_counts)))
            axes[idx].set_yticklabels(value_counts.index)
            axes[idx].set_xlabel('Count')
            axes[idx].set_title(f'{col}')
            axes[idx].invert_yaxis()
    
    # Hide empty subplots
    for idx in range(len(columns), len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Categorical Features Distribution', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved plot to {save_path}")
    
    plt.show()


def plot_numerical_distribution(df, columns, save_path=None):
    """
    Plot distribution of numerical variables
    
    Args:
        df (pd.DataFrame): Input dataframe
        columns (list): List of numerical columns to plot
        save_path (str): Path to save figure
    """
    set_plot_style()
    
    fig, axes = plt.subplots(len(columns), 2, figsize=(14, len(columns)*4))
    if len(columns) == 1:
        axes = axes.reshape(1, -1)
    
    for idx, col in enumerate(columns):
        # Histogram
        axes[idx, 0].hist(df[col].dropna(), bins=30, edgecolor='black', alpha=0.7)
        axes[idx, 0].set_xlabel(col)
        axes[idx, 0].set_ylabel('Frequency')
        axes[idx, 0].set_title(f'{col} - Histogram')
        
        # Box plot
        axes[idx, 1].boxplot(df[col].dropna(), vert=False)
        axes[idx, 1].set_xlabel(col)
        axes[idx, 1].set_title(f'{col} - Box Plot')
    
    plt.suptitle('Numerical Features Distribution', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved plot to {save_path}")
    
    plt.show()


def plot_correlation_heatmap(df, save_path=None):
    """
    Plot correlation heatmap for numerical features
    
    Args:
        df (pd.DataFrame): Input dataframe
        save_path (str): Path to save figure
    """
    set_plot_style()
    
    # Select only numerical columns
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    corr = df[num_cols].corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved plot to {save_path}")
    
    plt.show()


def plot_target_vs_categorical(df, cat_col, target_col='target', save_path=None):
    """
    Plot categorical feature vs target
    
    Args:
        df (pd.DataFrame): Input dataframe
        cat_col (str): Categorical column name
        target_col (str): Target column name
        save_path (str): Path to save figure
    """
    set_plot_style()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Count plot
    pd.crosstab(df[cat_col], df[target_col]).plot(kind='bar', ax=ax1, color=['#2ecc71', '#e74c3c'])
    ax1.set_xlabel(cat_col)
    ax1.set_ylabel('Count')
    ax1.set_title(f'{cat_col} vs Target (Count)')
    ax1.legend(['Not Looking', 'Looking'])
    ax1.tick_params(axis='x', rotation=45)
    
    # Percentage plot
    ct = pd.crosstab(df[cat_col], df[target_col], normalize='index') * 100
    ct.plot(kind='bar', stacked=True, ax=ax2, color=['#2ecc71', '#e74c3c'])
    ax2.set_xlabel(cat_col)
    ax2.set_ylabel('Percentage')
    ax2.set_title(f'{cat_col} vs Target (Percentage)')
    ax2.legend(['Not Looking', 'Looking'])
    ax2.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved plot to {save_path}")
    
    plt.show()


if __name__ == "__main__":
    # Test visualization functions
    from data_loader import load_train_data
    
    print("Testing visualization module...")
    df = load_train_data()
    
    if df is not None:
        plot_target_distribution(df['target'])
        print("✓ Visualization module tested successfully")

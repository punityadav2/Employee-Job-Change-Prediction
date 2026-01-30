"""
Model evaluation functions for HR Analytics project
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
from src.utils import set_plot_style
import config


def calculate_metrics(y_true, y_pred, y_pred_proba=None):
    """
    Calculate classification metrics
    
    Args:
        y_true (array): True labels
        y_pred (array): Predicted labels
        y_pred_proba (array): Predicted probabilities
        
    Returns:
        dict: Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0)
    }
    
    if y_pred_proba is not None:
        metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
    
    return metrics


def print_metrics(metrics, model_name="Model"):
    """
    Print classification metrics in formatted way
    
    Args:
        metrics (dict): Dictionary of metrics
        model_name (str): Name of the model
    """
    print(f"\n{'='*70}")
    print(f"  {model_name.upper()} - PERFORMANCE METRICS")
    print(f"{'='*70}")
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  F1-Score  : {metrics['f1_score']:.4f}")
    if 'roc_auc' in metrics:
        print(f"  ROC-AUC   : {metrics['roc_auc']:.4f}")
    print(f"{'='*70}\n")


def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix", save_path=None):
    """
    Plot confusion matrix
    
    Args:
        y_true (array): True labels
        y_pred (array): Predicted labels
        title (str): Plot title
        save_path (str): Path to save figure
    """
    set_plot_style()
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['Not Looking', 'Looking'],
                yticklabels=['Not Looking', 'Looking'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(title, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved confusion matrix to {save_path}")
    
    plt.show()


def plot_roc_curve(y_true, y_pred_proba, title="ROC Curve", save_path=None):
    """
    Plot ROC curve
    
    Args:
        y_true (array): True labels
        y_pred_proba (array): Predicted probabilities
        title (str): Plot title
        save_path (str): Path to save figure
    """
    set_plot_style()
    
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    roc_auc = roc_auc_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved ROC curve to {save_path}")
    
    plt.show()


def plot_feature_importance(model, feature_names, top_n=20, title="Feature Importance", save_path=None):
    """
    Plot feature importance for tree-based models
    
    Args:
        model: Trained model with feature_importances_ attribute
        feature_names (list): List of feature names
        top_n (int): Number of top features to display
        title (str): Plot title
        save_path (str): Path to save figure
    """
    set_plot_style()
    
    if not hasattr(model, 'feature_importances_'):
        print("⚠ Warning: Model does not have feature_importances_ attribute")
        return
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(top_n), importances[indices])
    plt.yticks(range(top_n), [feature_names[i] for i in indices])
    plt.xlabel('Importance')
    plt.title(title, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved feature importance plot to {save_path}")
    
    plt.show()


def generate_classification_report(y_true, y_pred, target_names=None):
    """
    Generate and print classification report
    
    Args:
        y_true (array): True labels
        y_pred (array): Predicted labels
        target_names (list): Target class names
    """
    if target_names is None:
        target_names = ['Not Looking', 'Looking']
    
    print("\n" + "="*70)
    print("  CLASSIFICATION REPORT")
    print("="*70)
    print(classification_report(y_true, y_pred, target_names=target_names))


def evaluate_model(model, X_test, y_test, model_name="Model", save_dir=None):
    """
    Comprehensive model evaluation
    
    Args:
        model: Trained model
        X_test (pd.DataFrame): Test features
        y_test (pd.Series): Test target
        model_name (str): Name of the model
        save_dir (str): Directory to save plots
        
    Returns:
        dict: Dictionary of metrics
    """
    print(f"\n{'='*70}")
    print(f"  EVALUATING {model_name.upper()}")
    print(f"{'='*70}\n")
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    metrics = calculate_metrics(y_test, y_pred, y_pred_proba)
    print_metrics(metrics, model_name)
    
    # Classification report
    generate_classification_report(y_test, y_pred)
    
    # Plots
    if save_dir:
        cm_path = f"{save_dir}/{model_name}_confusion_matrix.png"
        roc_path = f"{save_dir}/{model_name}_roc_curve.png"
    else:
        cm_path = None
        roc_path = None
    
    plot_confusion_matrix(y_test, y_pred, f"{model_name} - Confusion Matrix", cm_path)
    
    if y_pred_proba is not None:
        plot_roc_curve(y_test, y_pred_proba, f"{model_name} - ROC Curve", roc_path)
    
    # Feature importance for tree-based models
    if hasattr(model, 'feature_importances_'):
        fi_path = f"{save_dir}/{model_name}_feature_importance.png" if save_dir else None
        plot_feature_importance(model, X_test.columns, title=f"{model_name} - Feature Importance", save_path=fi_path)
    
    return metrics


if __name__ == "__main__":
    # Test evaluation functions
    print("Testing evaluation module...")
    print("✓ Evaluation module created successfully")

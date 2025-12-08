"""
Evaluation metrics for LabMemo experiments.
"""

import numpy as np
from typing import Dict


def compute_regression_metrics(
    predictions: np.ndarray,
    targets: np.ndarray
) -> Dict[str, float]:
    """
    Compute regression metrics for L-Concept experiment.
    
    Args:
        predictions: Predicted c values
        targets: True c values
        
    Returns:
        Dictionary with MSE, RMSE, mean/std relative error
    """
    predictions = np.asarray(predictions).flatten()
    targets = np.asarray(targets).flatten()
    
    # Mean squared error
    mse = np.mean((predictions - targets) ** 2)
    rmse = np.sqrt(mse)
    
    # Relative error (per sample)
    rel_errors = np.abs(predictions - targets) / np.abs(targets)
    mean_rel_error = np.mean(rel_errors)
    std_rel_error = np.std(rel_errors)
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mean_rel_error': mean_rel_error,
        'mean_rel_error_pct': mean_rel_error * 100,
        'std_rel_error': std_rel_error,
        'std_rel_error_pct': std_rel_error * 100
    }


def compute_classification_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    n_classes: int = 5
) -> Dict[str, float]:
    """
    Compute classification metrics for L-Forgetting experiment.
    
    Args:
        predictions: Predicted class logits or probabilities
        targets: True class labels
        n_classes: Number of classes
        
    Returns:
        Dictionary with accuracy and per-class accuracies
    """
    predictions = np.asarray(predictions)
    targets = np.asarray(targets).flatten()
    
    # Convert logits to class predictions
    if predictions.ndim == 2:
        pred_classes = np.argmax(predictions, axis=1)
    else:
        pred_classes = predictions.flatten()
    
    # Overall accuracy
    accuracy = np.mean(pred_classes == targets)
    
    # Per-class accuracy
    per_class_acc = {}
    for c in range(n_classes):
        mask = targets == c
        if mask.sum() > 0:
            per_class_acc[f'class_{c}_acc'] = np.mean(pred_classes[mask] == targets[mask])
        else:
            per_class_acc[f'class_{c}_acc'] = 0.0
    
    return {
        'accuracy': accuracy,
        'accuracy_pct': accuracy * 100,
        **per_class_acc
    }


def compute_forgetting(
    acc_before: float,
    acc_after: float
) -> float:
    """
    Compute forgetting rate.
    
    Args:
        acc_before: Accuracy on task immediately after training on it
        acc_after: Accuracy on task after training on subsequent tasks
        
    Returns:
        Forgetting rate (positive = forgetting occurred)
    """
    return acc_before - acc_after


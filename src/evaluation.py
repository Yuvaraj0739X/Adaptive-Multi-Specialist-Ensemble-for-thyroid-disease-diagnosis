"""
Metrics calculation, model comparison, and LaTeX export utilities.
"""

import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from src.config import CONFIG


def calculate_metrics(y_true, y_pred, y_proba=None):
    """
    Calculate classification metrics.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        y_proba: Predicted probabilities for the positive class (optional).

    Returns:
        Dict with Accuracy, Precision, Recall, F1, and AUROC.
    """
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1': f1_score(y_true, y_pred, zero_division=0),
    }

    if y_proba is not None:
        metrics['AUROC'] = roc_auc_score(y_true, y_proba)

    return metrics


def create_confusion_matrix(y_true, y_pred):
    """
    Build a confusion matrix.

    Returns:
        2x2 numpy array: [[TN, FP], [FN, TP]]
    """
    return confusion_matrix(y_true, y_pred)


def evaluate_model(model, X_test, y_test):
    """
    Run full evaluation on a specialist or sklearn model.

    Args:
        model: Object with predict() and predict_proba() methods.
        X_test: Test features.
        y_test: Test labels.

    Returns:
        Dict with metrics, predictions, and probabilities.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = calculate_metrics(y_test, y_pred, y_proba)
    cm = create_confusion_matrix(y_test, y_pred)

    return {
        'metrics': metrics,
        'y_pred': y_pred,
        'y_proba': y_proba,
        'confusion_matrix': cm,
    }


def evaluate_ensemble(ensemble, X_test, y_test):
    """
    Run full evaluation on the AdaptiveEnsemble.

    Args:
        ensemble: AdaptiveEnsemble instance.
        X_test: Test features.
        y_test: Test labels.

    Returns:
        Dict with metrics, predictions, probabilities, and referral info.
    """
    proba = ensemble.predict_proba(X_test)
    y_pred = np.argmax(proba, axis=1)
    y_proba = proba[:, 1]
    confidence = np.max(proba, axis=1)
    referral_flags = confidence < ensemble.confidence_threshold

    metrics = calculate_metrics(y_test, y_pred, y_proba)
    cm = create_confusion_matrix(y_test, y_pred)

    return {
        'metrics': metrics,
        'y_pred': y_pred,
        'y_proba': y_proba,
        'confidence': confidence,
        'referral_flags': referral_flags,
        'confusion_matrix': cm,
    }


def compare_models(results_dict):
    """
    Build a comparison table from multiple model results.

    Args:
        results_dict: Dict mapping model name to its metrics dict.

    Returns:
        DataFrame with models as rows and metrics as columns.
    """
    rows = []
    for name, metrics in results_dict.items():
        row = {'Model': name}
        row.update(metrics)
        rows.append(row)

    df = pd.DataFrame(rows).set_index('Model')

    # Format to 4 decimal places for display
    df = df.round(4)
    return df


def export_latex_table(results_df, filepath, caption=None, label=None):
    """
    Export a comparison DataFrame as a LaTeX table.

    Args:
        results_df: DataFrame (from compare_models).
        filepath: Output .tex file path.
        caption: Optional table caption.
        label: Optional table label for referencing.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    # Build LaTeX string
    n_cols = len(results_df.columns)
    col_fmt = 'l' + 'c' * n_cols

    lines = []
    lines.append(r'\begin{table}[htbp]')
    lines.append(r'\centering')
    if caption:
        lines.append(r'\caption{' + caption + '}')
    if label:
        lines.append(r'\label{' + label + '}')
    lines.append(r'\begin{tabular}{' + col_fmt + '}')
    lines.append(r'\toprule')

    # Header
    header = 'Model & ' + ' & '.join(results_df.columns) + r' \\'
    lines.append(header)
    lines.append(r'\midrule')

    # Rows
    for model_name, row in results_df.iterrows():
        vals = ' & '.join(f'{v:.4f}' for v in row.values)
        lines.append(f'{model_name} & {vals}' + r' \\')

    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}')
    lines.append(r'\end{table}')

    latex_str = '\n'.join(lines)

    with open(filepath, 'w') as f:
        f.write(latex_str)

    print(f"LaTeX table saved to {filepath}")


def save_metrics_csv(metrics_dict, filepath):
    """
    Save a single model's metrics dict to CSV.

    Args:
        metrics_dict: Dict of {metric_name: value}.
        filepath: Output CSV path.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    pd.DataFrame([metrics_dict]).to_csv(filepath, index=False)
    print(f"Metrics saved to {filepath}")

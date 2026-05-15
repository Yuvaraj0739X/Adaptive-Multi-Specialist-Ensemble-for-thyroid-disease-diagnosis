"""
Publication-quality plotting functions (300 DPI PNG).
"""

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
import shap

from src.config import CONFIG

# Global style
sns.set_theme(style='whitegrid', font_scale=1.2)
DPI = CONFIG['FIGURE_DPI']
FIG_DIR = CONFIG['FIGURES_PATH']


def _save(fig, filename):
    """Save figure to the figures directory."""
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, filename)
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# ──────────────────────────────────────────────────────────────
# Figure 2: Confusion Matrices
# ──────────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, title, save_name):
    """
    Plot a single confusion matrix heatmap.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        title: Plot title.
        save_name: Output filename (e.g. 'confusion_matrix_hormonal.png').
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', ax=ax,
        xticklabels=['Negative', 'Sick'],
        yticklabels=['Negative', 'Sick'],
    )
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(title)
    _save(fig, save_name)


def plot_all_confusion_matrices(y_true, preds_dict):
    """
    Plot confusion matrices for multiple models in a 2x2 grid.

    Args:
        y_true: Ground-truth labels.
        preds_dict: Dict mapping model name to y_pred array.
    """
    names = list(preds_dict.keys())
    n = len(names)
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(12, 5 * rows))
    axes = axes.flatten() if n > 1 else [axes]

    for i, name in enumerate(names):
        cm = confusion_matrix(y_true, preds_dict[name])
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
            xticklabels=['Negative', 'Sick'],
            yticklabels=['Negative', 'Sick'],
        )
        axes[i].set_xlabel('Predicted')
        axes[i].set_ylabel('Actual')
        axes[i].set_title(name)

    # Hide unused axes
    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle('Confusion Matrices', fontsize=16, y=1.02)
    fig.tight_layout()
    _save(fig, 'confusion_matrices_grid.png')


# ──────────────────────────────────────────────────────────────
# Figure 3: Performance Comparison
# ──────────────────────────────────────────────────────────────

def plot_performance_comparison(results_dict, save_name='performance_comparison.png'):
    """
    Grouped bar chart comparing metrics across models.

    Args:
        results_dict: Dict mapping model name to metrics dict.
        save_name: Output filename.
    """
    df = pd.DataFrame(results_dict).T
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1']
    df_plot = df[metrics]

    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(df_plot))
    width = 0.18
    colors = sns.color_palette('Set2', len(metrics))

    for i, metric in enumerate(metrics):
        offset = (i - len(metrics) / 2 + 0.5) * width
        bars = ax.bar(x + offset, df_plot[metric], width,
                      label=metric, color=colors[i])

    ax.set_xticks(x)
    ax.set_xticklabels(df_plot.index, rotation=30, ha='right')
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Score')
    ax.set_title('Performance Comparison Across Models')
    ax.legend(loc='upper left')
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.3)
    fig.tight_layout()
    _save(fig, save_name)


# ──────────────────────────────────────────────────────────────
# Figure 4: SHAP Summary Plots
# ──────────────────────────────────────────────────────────────

def plot_shap_summary(model, X_test, feature_names, save_name, title=None, max_display=10):
    """
    SHAP beeswarm summary plot for a specialist.

    Args:
        model: Trained LGBM model (the .model attribute of SpecialistModel).
        X_test: Test features (subset matching this specialist).
        feature_names: List of feature names.
        save_name: Output filename.
        title: Optional plot title.
        max_display: Number of top features to show.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # For binary classification, shap_values may be a list of [class_0, class_1]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # Use positive class (sick)

    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(
        shap_values, X_test,
        feature_names=feature_names,
        max_display=max_display,
        show=False,
    )
    if title:
        plt.title(title, fontsize=14)
    fig = plt.gcf()
    fig.tight_layout()
    _save(fig, save_name)


def plot_all_shap(specialists, X_test):
    """
    Generate SHAP plots for all three specialists.

    Args:
        specialists: Dict of SpecialistModel instances.
        X_test: Full test features DataFrame.
    """
    for key, specialist in specialists.items():
        X_subset = X_test[specialist.feature_list]
        plot_shap_summary(
            specialist.model,
            X_subset,
            specialist.feature_list,
            save_name=f'shap_{key}.png',
            title=f'SHAP Summary - {specialist.name} Specialist',
        )


# ──────────────────────────────────────────────────────────────
# Figure 5: Specialist Weight Distribution
# ──────────────────────────────────────────────────────────────

def plot_specialist_weights(ensemble, X_test, save_name='specialist_distribution.png'):
    """
    Pie chart showing percentage of samples dominated by each specialist,
    plus a box plot of weight distributions.

    Args:
        ensemble: AdaptiveEnsemble instance.
        X_test: Test features DataFrame.
        save_name: Output filename.
    """
    contribs = ensemble.get_specialist_contributions(X_test)
    _, details = ensemble.predict_proba(X_test, return_details=True)
    weights = details['weights']
    keys = ensemble.specialist_keys

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Pie chart — dominance
    counts = contribs['dominance_counts']
    labels = [k.capitalize() for k in keys]
    sizes = [counts.get(k, 0) for k in keys]
    colors = sns.color_palette('Set2', len(keys))
    ax1.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
    ax1.set_title('Dominant Specialist per Sample')

    # Box plot — weight distributions
    weight_df = pd.DataFrame(weights, columns=[k.capitalize() for k in keys])
    weight_df.plot.box(ax=ax2, patch_artist=True)
    ax2.set_ylabel('Weight')
    ax2.set_title('Specialist Weight Distributions')

    fig.suptitle('Specialist Contribution Analysis', fontsize=14, y=1.02)
    fig.tight_layout()
    _save(fig, save_name)


# ──────────────────────────────────────────────────────────────
# Figure 6: ROC Curves
# ──────────────────────────────────────────────────────────────

def plot_roc_curves(y_true, proba_dict, save_name='roc_curves.png'):
    """
    Overlay ROC curves for multiple models.

    Args:
        y_true: Ground-truth labels.
        proba_dict: Dict mapping model name to predicted probabilities
                    for the positive class.
        save_name: Output filename.
    """
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = sns.color_palette('tab10', len(proba_dict))

    for (name, y_proba), color in zip(proba_dict.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f'{name} (AUC = {roc_auc:.4f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label='Random')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves')
    ax.legend(loc='lower right', fontsize=9)
    fig.tight_layout()
    _save(fig, save_name)


# ──────────────────────────────────────────────────────────────
# Figure 7: Class Distribution (Before / After SMOTE-NC)
# ──────────────────────────────────────────────────────────────

def plot_class_distribution(y_before, y_after, save_name='class_distribution.png'):
    """
    Side-by-side bar charts showing class counts before and after SMOTE-NC.

    Args:
        y_before: Training labels before balancing.
        y_after: Training labels after balancing.
        save_name: Output filename.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    labels = ['Negative', 'Sick']
    colors = sns.color_palette('Set2', 2)

    # Before
    counts_before = [int((y_before == 0).sum()), int((y_before == 1).sum())]
    bars1 = ax1.bar(labels, counts_before, color=colors)
    ax1.set_title('Before SMOTE-NC')
    ax1.set_ylabel('Sample Count')
    for bar, count in zip(bars1, counts_before):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
                 str(count), ha='center', fontweight='bold')

    # After
    counts_after = [int((y_after == 0).sum()), int((y_after == 1).sum())]
    bars2 = ax2.bar(labels, counts_after, color=colors)
    ax2.set_title('After SMOTE-NC')
    ax2.set_ylabel('Sample Count')
    for bar, count in zip(bars2, counts_after):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
                 str(count), ha='center', fontweight='bold')

    fig.suptitle('Class Distribution: Training Set', fontsize=14, y=1.02)
    fig.tight_layout()
    _save(fig, save_name)


# ──────────────────────────────────────────────────────────────
# Orchestrator
# ──────────────────────────────────────────────────────────────

def generate_all_plots():
    """
    Generate all publication-quality figures. Requires trained models
    and processed data on disk.
    """
    from src.models import SpecialistModel
    from src.ensemble import AdaptiveEnsemble
    from src.evaluation import evaluate_model, calculate_metrics

    # Load data
    X_test = pd.read_csv(os.path.join(CONFIG['PROCESSED_DATA_PATH'], 'X_test.csv'))
    y_test = pd.read_csv(os.path.join(CONFIG['PROCESSED_DATA_PATH'], 'y_test.csv')).squeeze()
    y_train = pd.read_csv(os.path.join(CONFIG['PROCESSED_DATA_PATH'], 'y_train.csv')).squeeze()
    y_train_bal = pd.read_csv(os.path.join(CONFIG['PROCESSED_DATA_PATH'], 'y_train_balanced.csv')).squeeze()

    # Load specialists
    specialists = {}
    for name in ['hormonal', 'clinical', 'generalist']:
        path = os.path.join(CONFIG['MODEL_PATH'], f'{name}_specialist.pkl')
        specialists[name] = SpecialistModel.load_model(path)

    ensemble = AdaptiveEnsemble(specialists)

    print("\n--- Generating Figures ---\n")

    # Figure 2: Individual confusion matrices + grid
    preds_dict = {}
    proba_dict = {}
    all_results = {}

    for key, model in specialists.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        label = f'{model.name} Specialist'
        preds_dict[label] = y_pred
        proba_dict[label] = y_proba
        all_results[label] = calculate_metrics(y_test, y_pred, y_proba)

        plot_confusion_matrix(
            y_test, y_pred,
            title=f'Confusion Matrix - {model.name} Specialist',
            save_name=f'confusion_matrix_{key}.png',
        )

    # Ensemble predictions
    ens_proba = ensemble.predict_proba(X_test)
    ens_pred = np.argmax(ens_proba, axis=1)
    preds_dict['Adaptive Ensemble'] = ens_pred
    proba_dict['Adaptive Ensemble'] = ens_proba[:, 1]
    all_results['Adaptive Ensemble'] = calculate_metrics(
        y_test, ens_pred, ens_proba[:, 1]
    )

    plot_confusion_matrix(
        y_test, ens_pred,
        title='Confusion Matrix - Adaptive Ensemble',
        save_name='confusion_matrix_ensemble.png',
    )
    plot_all_confusion_matrices(y_test, preds_dict)

    # Figure 3: Performance comparison
    plot_performance_comparison(all_results)

    # Figure 4: SHAP
    plot_all_shap(specialists, X_test)

    # Figure 5: Specialist weights
    plot_specialist_weights(ensemble, X_test)

    # Figure 6: ROC curves
    plot_roc_curves(y_test, proba_dict)

    # Figure 7: Class distribution
    plot_class_distribution(y_train, y_train_bal)

    print("\nAll figures generated successfully.")

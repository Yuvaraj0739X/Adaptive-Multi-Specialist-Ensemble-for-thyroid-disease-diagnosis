"""
TensorBoard logging utilities for training and evaluation.
"""

import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from tensorboardX import SummaryWriter

from src.config import CONFIG


class TBLogger:
    """Wrapper around TensorBoard SummaryWriter."""

    def __init__(self, experiment_name='experiment_1'):
        log_dir = os.path.join(CONFIG['LOGS_PATH'], experiment_name)
        self.writer = SummaryWriter(log_dir=log_dir)
        print(f"TensorBoard logging to: {log_dir}")

    def log_scalar(self, tag, value, step=0):
        self.writer.add_scalar(tag, value, step)

    def log_scalars(self, main_tag, tag_value_dict, step=0):
        self.writer.add_scalars(main_tag, tag_value_dict, step)

    def log_specialist_training(self, specialist_name, metrics_dict, step=0):
        """Log training metrics for a specialist."""
        for metric, value in metrics_dict.items():
            tag = f'Training/{specialist_name}/{metric}'
            self.writer.add_scalar(tag, value, step)

    def log_feature_importance(self, specialist_name, importance_dict, step=0):
        """Log feature importance as a bar chart figure."""
        sorted_items = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        features = [x[0] for x in sorted_items]
        values = [x[1] for x in sorted_items]

        fig, ax = plt.subplots(figsize=(10, max(4, len(features) * 0.4)))
        ax.barh(range(len(features)), values, color=sns.color_palette('Set2', len(features)))
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features)
        ax.invert_yaxis()
        ax.set_xlabel('Importance')
        ax.set_title(f'{specialist_name} - Feature Importance')
        fig.tight_layout()

        self.writer.add_figure(f'FeatureImportance/{specialist_name}', fig, step)
        plt.close(fig)

    def log_confusion_matrix(self, tag, y_true, y_pred, step=0):
        """Log a confusion matrix as an image."""
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Negative', 'Sick'],
            yticklabels=['Negative', 'Sick'],
        )
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title(tag)
        fig.tight_layout()

        self.writer.add_figure(f'ConfusionMatrix/{tag}', fig, step)
        plt.close(fig)

    def log_roc_curve(self, tag, y_true, y_proba, step=0):
        """Log an ROC curve as a figure."""
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)

        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(fpr, tpr, lw=2, label=f'AUC = {roc_auc:.4f}')
        ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'ROC Curve - {tag}')
        ax.legend(loc='lower right')
        fig.tight_layout()

        self.writer.add_figure(f'ROC/{tag}', fig, step)
        plt.close(fig)

    def log_evaluation_metrics(self, model_name, metrics_dict, step=0):
        """Log all evaluation metrics for a model."""
        for metric, value in metrics_dict.items():
            self.writer.add_scalar(f'Evaluation/{metric}/{model_name}', value, step)

    def log_weight_distribution(self, weights, specialist_keys, step=0):
        """Log specialist weight distributions as histograms."""
        for i, key in enumerate(specialist_keys):
            self.writer.add_histogram(
                f'Weights/{key.capitalize()}', weights[:, i], step
            )

    def close(self):
        self.writer.close()

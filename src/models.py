"""
Specialist model classes and training utilities.
"""

import os

import joblib
import numpy as np
from lightgbm import LGBMClassifier

from src.config import CONFIG, get_lgbm_params


class SpecialistModel:
    """Wrapper around LGBMClassifier for a feature-group specialist."""

    def __init__(self, name, feature_list, params=None):
        """
        Args:
            name: Specialist name (e.g., 'Hormonal', 'Clinical', 'Generalist').
            feature_list: List of feature column names this specialist uses.
            params: Dict of LGBM hyperparameters. Defaults to get_lgbm_params().
        """
        self.name = name
        self.feature_list = feature_list
        self.params = params or get_lgbm_params()
        self.model = LGBMClassifier(**self.params)
        self.is_fitted = False

    def _select_features(self, X):
        """Extract this specialist's feature subset from X."""
        return X[self.feature_list]

    def fit(self, X, y, eval_set=None):
        """
        Train the LGBM model on this specialist's feature subset.

        Args:
            X: Training features DataFrame.
            y: Training labels.
            eval_set: Optional list of (X_val, y_val) for early monitoring.
        """
        X_subset = self._select_features(X)

        fit_params = {}
        if eval_set is not None:
            fit_params['eval_set'] = [
                (self._select_features(eval_set[0]), eval_set[1])
            ]

        self.model.fit(X_subset, y, **fit_params)
        self.is_fitted = True

        print(f"[{self.name}] Trained on {X_subset.shape[0]} samples, "
              f"{X_subset.shape[1]} features")

    def predict_proba(self, X):
        """Return probability predictions [prob_class_0, prob_class_1] per sample."""
        X_subset = self._select_features(X)
        return self.model.predict_proba(X_subset)

    def predict(self, X):
        """Return class predictions (0 or 1)."""
        X_subset = self._select_features(X)
        return self.model.predict(X_subset)

    def get_feature_importance(self):
        """
        Return feature importance as a dict {feature_name: importance_score}.
        """
        importances = self.model.feature_importances_
        return dict(zip(self.feature_list, importances))

    def save_model(self, filepath=None):
        """
        Save the specialist (model + metadata) to disk.

        Args:
            filepath: Full path for the .pkl file.
                      Defaults to models/checkpoints/<name>_specialist.pkl
        """
        if filepath is None:
            filename = f"{self.name.lower()}_specialist.pkl"
            filepath = os.path.join(CONFIG['MODEL_PATH'], filename)

        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        data = {
            'name': self.name,
            'feature_list': self.feature_list,
            'params': self.params,
            'model': self.model,
        }
        joblib.dump(data, filepath)
        print(f"[{self.name}] Model saved to {filepath}")

    @classmethod
    def load_model(cls, filepath):
        """
        Load a specialist from a .pkl file.

        Args:
            filepath: Path to the saved .pkl file.

        Returns:
            SpecialistModel instance with the loaded model.
        """
        data = joblib.load(filepath)
        specialist = cls(
            name=data['name'],
            feature_list=data['feature_list'],
            params=data['params'],
        )
        specialist.model = data['model']
        specialist.is_fitted = True
        print(f"[{data['name']}] Model loaded from {filepath}")
        return specialist


def create_specialists(hormonal_features, clinical_features, all_features):
    """
    Initialize all three specialist models.

    Args:
        hormonal_features: List of hormonal feature column names.
        clinical_features: List of clinical feature column names.
        all_features: List of all feature column names.

    Returns:
        Dict with keys 'hormonal', 'clinical', 'generalist'.
    """
    return {
        'hormonal': SpecialistModel('Hormonal', hormonal_features),
        'clinical': SpecialistModel('Clinical', clinical_features),
        'generalist': SpecialistModel('Generalist', all_features),
    }

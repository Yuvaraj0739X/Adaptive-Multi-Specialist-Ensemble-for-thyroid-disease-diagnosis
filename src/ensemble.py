"""
Adaptive ensemble: uncertainty quantification, dynamic weighting, and
confidence-based referral system.
"""

import numpy as np
import pandas as pd

from src.config import CONFIG


def calculate_uncertainty(probabilities):
    """
    Calculate uncertainty from a probability distribution.

    Uncertainty = 1 - max(p), ranging from 0.0 (certain) to 0.5 (coin flip).

    Args:
        probabilities: array of shape (n_classes,) or (n_samples, n_classes).

    Returns:
        Float or 1-D array of uncertainties.
    """
    probabilities = np.asarray(probabilities)
    confidence = np.max(probabilities, axis=-1)
    return 1.0 - confidence


def calculate_adaptive_weights(uncertainties, eps=1e-8):
    """
    Compute normalized weights inversely proportional to uncertainty.

    w_i = (1 / u_i) / sum(1 / u_j)

    Args:
        uncertainties: array of shape (n_specialists,) for one sample,
                       or (n_samples, n_specialists) for a batch.
        eps: Small constant to avoid division by zero when uncertainty is 0.

    Returns:
        Array of same shape with weights summing to 1 along the specialist axis.
    """
    uncertainties = np.asarray(uncertainties, dtype=np.float64)
    inverse = 1.0 / (uncertainties + eps)

    if inverse.ndim == 1:
        return inverse / inverse.sum()
    else:
        return inverse / inverse.sum(axis=1, keepdims=True)


class AdaptiveEnsemble:
    """Uncertainty-aware ensemble that fuses specialist predictions."""

    def __init__(self, specialists_dict):
        """
        Args:
            specialists_dict: Dict mapping specialist key to SpecialistModel
                              instance. Expected keys: 'hormonal', 'clinical',
                              'generalist'.
        """
        self.specialists = specialists_dict
        self.specialist_keys = list(specialists_dict.keys())
        self.confidence_threshold = CONFIG['CONFIDENCE_THRESHOLD']

    def predict_proba(self, X, return_details=False):
        """
        Compute adaptive-weighted ensemble probabilities.

        Args:
            X: Test features DataFrame.
            return_details: If True, also return per-specialist probabilities,
                            uncertainties, and weights.

        Returns:
            ensemble_proba: array (n_samples, 2)
            If return_details=True, also returns a dict with:
                'specialist_proba': dict of arrays per specialist
                'uncertainties': array (n_samples, n_specialists)
                'weights': array (n_samples, n_specialists)
        """
        n_samples = X.shape[0]
        n_specialists = len(self.specialist_keys)

        # Collect predictions from all specialists
        all_proba = {}
        for key in self.specialist_keys:
            all_proba[key] = self.specialists[key].predict_proba(X)

        # Stack into (n_samples, n_specialists, n_classes)
        proba_stack = np.stack(
            [all_proba[k] for k in self.specialist_keys], axis=1
        )

        # Uncertainties: (n_samples, n_specialists)
        uncertainties = np.array([
            calculate_uncertainty(all_proba[k])
            for k in self.specialist_keys
        ]).T  # transpose to (n_samples, n_specialists)

        # Adaptive weights: (n_samples, n_specialists)
        weights = calculate_adaptive_weights(uncertainties)

        # Weighted fusion: p_ensemble = sum(w_i * p_i)
        # weights shape: (n_samples, n_specialists, 1) for broadcasting
        ensemble_proba = np.sum(
            weights[:, :, np.newaxis] * proba_stack, axis=1
        )

        if return_details:
            details = {
                'specialist_proba': all_proba,
                'uncertainties': uncertainties,
                'weights': weights,
            }
            return ensemble_proba, details

        return ensemble_proba

    def predict(self, X, return_full=False):
        """
        Make ensemble predictions with confidence-based referral.

        Args:
            X: Test features DataFrame.
            return_full: If True, return a DataFrame with all details.

        Returns:
            If return_full=False:
                Tuple of (predictions, confidence, referral_flags)
            If return_full=True:
                DataFrame with columns: prediction, confidence, referral_flag,
                and per-specialist weights.
        """
        ensemble_proba, details = self.predict_proba(X, return_details=True)

        predictions = np.argmax(ensemble_proba, axis=1)
        confidence = np.max(ensemble_proba, axis=1)
        referral_flags = confidence < self.confidence_threshold

        if not return_full:
            return predictions, confidence, referral_flags

        # Build detailed results DataFrame
        results = pd.DataFrame({
            'prediction': predictions,
            'prob_negative': ensemble_proba[:, 0],
            'prob_sick': ensemble_proba[:, 1],
            'confidence': confidence,
            'referral_flag': referral_flags,
        })

        # Add per-specialist weights
        for i, key in enumerate(self.specialist_keys):
            results[f'weight_{key}'] = details['weights'][:, i]

        # Add per-specialist uncertainties
        for i, key in enumerate(self.specialist_keys):
            results[f'uncertainty_{key}'] = details['uncertainties'][:, i]

        return results

    def get_specialist_contributions(self, X):
        """
        Analyze which specialist dominated for each sample.

        Args:
            X: Test features DataFrame.

        Returns:
            Dict with:
                'dominant_specialist': array of specialist keys per sample
                'weight_stats': DataFrame with mean/std/min/max weights
                'dominance_counts': Dict of {specialist: count}
        """
        _, details = self.predict_proba(X, return_details=True)
        weights = details['weights']

        # Dominant specialist per sample
        dominant_idx = np.argmax(weights, axis=1)
        dominant_specialist = np.array(
            [self.specialist_keys[i] for i in dominant_idx]
        )

        # Weight statistics
        weight_stats = pd.DataFrame(
            weights, columns=[f'{k}' for k in self.specialist_keys]
        ).describe().loc[['mean', 'std', 'min', 'max']]

        # Dominance counts
        unique, counts = np.unique(dominant_specialist, return_counts=True)
        dominance_counts = dict(zip(unique, counts))

        return {
            'dominant_specialist': dominant_specialist,
            'weight_stats': weight_stats,
            'dominance_counts': dominance_counts,
        }

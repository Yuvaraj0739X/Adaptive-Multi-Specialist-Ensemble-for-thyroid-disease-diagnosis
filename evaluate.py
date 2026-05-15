"""
Evaluation script: baselines, ablation study, specialist analysis, and referral analysis.
"""

import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTENC

from src.config import CONFIG, get_lgbm_params
from src.data_loader import load_data, split_features_target, get_feature_groups
from src.preprocessing import (
    handle_missing_values,
    encode_categorical,
    get_categorical_indices,
    apply_smote_nc,
)
from src.models import SpecialistModel, create_specialists
from src.ensemble import AdaptiveEnsemble, calculate_adaptive_weights, calculate_uncertainty
from src.evaluation import (
    calculate_metrics,
    evaluate_model,
    evaluate_ensemble,
    compare_models,
    export_latex_table,
    save_metrics_csv,
)


def load_test_data():
    """Load processed test set from disk."""
    X_test = pd.read_csv(os.path.join(CONFIG['PROCESSED_DATA_PATH'], 'X_test.csv'))
    y_test = pd.read_csv(os.path.join(CONFIG['PROCESSED_DATA_PATH'], 'y_test.csv')).squeeze()
    return X_test, y_test


def load_train_data(balanced=True):
    """Load processed training set from disk."""
    if balanced:
        X = pd.read_csv(os.path.join(CONFIG['PROCESSED_DATA_PATH'], 'X_train_balanced.csv'))
        y = pd.read_csv(os.path.join(CONFIG['PROCESSED_DATA_PATH'], 'y_train_balanced.csv')).squeeze()
    else:
        X = pd.read_csv(os.path.join(CONFIG['PROCESSED_DATA_PATH'], 'X_train.csv'))
        y = pd.read_csv(os.path.join(CONFIG['PROCESSED_DATA_PATH'], 'y_train.csv')).squeeze()
    return X, y


def load_specialists():
    """Load trained specialist models from disk."""
    specialists = {}
    for name in ['hormonal', 'clinical', 'generalist']:
        path = os.path.join(CONFIG['MODEL_PATH'], f'{name}_specialist.pkl')
        specialists[name] = SpecialistModel.load_model(path)
    return specialists


# ──────────────────────────────────────────────────────────────
# Baseline training & evaluation
# ──────────────────────────────────────────────────────────────

def run_baselines(X_train, y_train, X_test, y_test):
    """
    Train and evaluate baseline models:
      1. Logistic Regression
      2. Random Forest
      3. Single LGBM (all features, balanced data)

    Returns:
        Dict mapping model name to metrics dict.
    """
    results = {}

    # 1. Logistic Regression
    print("Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=CONFIG['RANDOM_STATE'])
    lr.fit(X_train, y_train)
    lr_eval = evaluate_model(lr, X_test, y_test)
    results['Logistic Regression'] = lr_eval['metrics']

    # 2. Random Forest
    print("Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=300, random_state=CONFIG['RANDOM_STATE'], n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_eval = evaluate_model(rf, X_test, y_test)
    results['Random Forest'] = rf_eval['metrics']

    # 3. Single LGBM
    print("Training Single LGBM...")
    lgbm = LGBMClassifier(**get_lgbm_params())
    lgbm.fit(X_train, y_train)
    lgbm_eval = evaluate_model(lgbm, X_test, y_test)
    results['Single LGBM'] = lgbm_eval['metrics']

    return results


def run_specialist_evaluation(specialists, X_test, y_test):
    """
    Evaluate each individual specialist.

    Returns:
        Dict mapping specialist name to metrics dict.
    """
    results = {}
    for key, model in specialists.items():
        name = f'{model.name} Specialist'
        ev = evaluate_model(model, X_test, y_test)
        results[name] = ev['metrics']
    return results


def run_voting_ensemble(specialists, X_test, y_test):
    """
    Simple equal-weight (1/3 each) voting ensemble.

    Returns:
        Dict with 'Simple Voting' -> metrics dict.
    """
    keys = list(specialists.keys())
    all_proba = np.stack(
        [specialists[k].predict_proba(X_test) for k in keys], axis=1
    )
    # Equal weights: average
    avg_proba = all_proba.mean(axis=1)
    y_pred = np.argmax(avg_proba, axis=1)
    y_proba = avg_proba[:, 1]

    metrics = calculate_metrics(y_test, y_pred, y_proba)
    return {'Simple Voting Ensemble': metrics}


def run_adaptive_ensemble_evaluation(specialists, X_test, y_test):
    """
    Evaluate our adaptive ensemble.

    Returns:
        Tuple of (metrics_dict, full_eval_dict)
    """
    ensemble = AdaptiveEnsemble(specialists)
    ev = evaluate_ensemble(ensemble, X_test, y_test)
    return {'Adaptive Ensemble (Ours)': ev['metrics']}, ev, ensemble


# ──────────────────────────────────────────────────────────────
# Ablation study
# ──────────────────────────────────────────────────────────────

def run_ablation(X_train_unbalanced, y_train_unbalanced,
                 X_train_balanced, y_train_balanced,
                 X_test, y_test):
    """
    Ablation study comparing:
      1. LGBM (no balancing)
      2. LGBM + SMOTE-NC
      3. Specialists (equal weights)
      4. Specialists (adaptive weights) — our method

    Returns:
        Dict mapping config name to metrics dict.
    """
    results = {}

    # 1. LGBM without balancing
    print("Ablation: LGBM (no balancing)...")
    lgbm_nb = LGBMClassifier(**get_lgbm_params())
    lgbm_nb.fit(X_train_unbalanced, y_train_unbalanced)
    ev = evaluate_model(lgbm_nb, X_test, y_test)
    results['LGBM (no balancing)'] = ev['metrics']

    # 2. LGBM + SMOTE-NC
    print("Ablation: LGBM + SMOTE-NC...")
    lgbm_bal = LGBMClassifier(**get_lgbm_params())
    lgbm_bal.fit(X_train_balanced, y_train_balanced)
    ev = evaluate_model(lgbm_bal, X_test, y_test)
    results['LGBM + SMOTE-NC'] = ev['metrics']

    # 3. Specialists with equal weights
    print("Ablation: Specialists (equal weights)...")
    hormonal, clinical, all_features = get_feature_groups(X_train_balanced)
    specs = create_specialists(hormonal, clinical, all_features)
    for s in specs.values():
        s.fit(X_train_balanced, y_train_balanced)

    keys = list(specs.keys())
    all_proba = np.stack(
        [specs[k].predict_proba(X_test) for k in keys], axis=1
    )
    avg_proba = all_proba.mean(axis=1)
    y_pred = np.argmax(avg_proba, axis=1)
    y_proba = avg_proba[:, 1]
    results['Specialists (equal weights)'] = calculate_metrics(y_test, y_pred, y_proba)

    # 4. Specialists with adaptive weights
    print("Ablation: Specialists (adaptive weights)...")
    ens = AdaptiveEnsemble(specs)
    ev = evaluate_ensemble(ens, X_test, y_test)
    results['Specialists (adaptive weights)'] = ev['metrics']

    return results


# ──────────────────────────────────────────────────────────────
# Specialist contribution & referral analysis
# ──────────────────────────────────────────────────────────────

def run_specialist_analysis(ensemble, X_test, y_test):
    """
    Analyze specialist contributions and referral system.

    Returns:
        Dict with analysis results.
    """
    contribs = ensemble.get_specialist_contributions(X_test)
    full_results = ensemble.predict(X_test, return_full=True)

    # Referral analysis
    referral_flags = full_results['referral_flag']
    n_flagged = referral_flags.sum()
    n_total = len(referral_flags)
    referral_rate = n_flagged / n_total

    analysis = {
        'dominance_counts': contribs['dominance_counts'],
        'weight_stats': contribs['weight_stats'],
        'referral_count': int(n_flagged),
        'referral_rate': referral_rate,
        'total_samples': n_total,
    }

    # Accuracy on flagged vs accepted
    if n_flagged > 0:
        flagged_mask = referral_flags.values
        accepted_mask = ~flagged_mask
        preds = full_results['prediction'].values

        if accepted_mask.sum() > 0:
            analysis['accuracy_accepted'] = (preds[accepted_mask] == y_test.values[accepted_mask]).mean()
        if flagged_mask.sum() > 0:
            analysis['accuracy_flagged'] = (preds[flagged_mask] == y_test.values[flagged_mask]).mean()
    else:
        analysis['accuracy_accepted'] = (full_results['prediction'].values == y_test.values).mean()
        analysis['accuracy_flagged'] = None

    return analysis


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    # Load data
    X_test, y_test = load_test_data()
    X_train_balanced, y_train_balanced = load_train_data(balanced=True)
    X_train_unbalanced, y_train_unbalanced = load_train_data(balanced=False)

    # Load trained specialists
    specialists = load_specialists()

    metrics_dir = CONFIG['METRICS_PATH']
    tables_dir = CONFIG['TABLES_PATH']
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    all_results = {}

    # ── 1. Baselines ──
    print("\n" + "=" * 60)
    print("BASELINE COMPARISONS")
    print("=" * 60)
    baseline_results = run_baselines(X_train_balanced, y_train_balanced, X_test, y_test)
    all_results.update(baseline_results)

    # ── 2. Individual specialists ──
    print("\n" + "=" * 60)
    print("INDIVIDUAL SPECIALIST EVALUATION")
    print("=" * 60)
    specialist_results = run_specialist_evaluation(specialists, X_test, y_test)
    all_results.update(specialist_results)

    # Save individual specialist metrics
    for key, model in specialists.items():
        ev = evaluate_model(model, X_test, y_test)
        save_metrics_csv(
            ev['metrics'],
            os.path.join(metrics_dir, f'{key}_metrics.csv'),
        )

    # ── 3. Simple voting ensemble ──
    print("\n" + "=" * 60)
    print("SIMPLE VOTING ENSEMBLE")
    print("=" * 60)
    voting_results = run_voting_ensemble(specialists, X_test, y_test)
    all_results.update(voting_results)

    # ── 4. Adaptive ensemble (ours) ──
    print("\n" + "=" * 60)
    print("ADAPTIVE ENSEMBLE (OURS)")
    print("=" * 60)
    adaptive_results, adaptive_eval, ensemble = run_adaptive_ensemble_evaluation(
        specialists, X_test, y_test
    )
    all_results.update(adaptive_results)

    save_metrics_csv(
        adaptive_eval['metrics'],
        os.path.join(metrics_dir, 'ensemble_metrics.csv'),
    )

    # ── 5. Full comparison table ──
    print("\n" + "=" * 60)
    print("PERFORMANCE COMPARISON")
    print("=" * 60)
    comparison_df = compare_models(all_results)
    print(comparison_df.to_string())

    comparison_df.to_csv(os.path.join(metrics_dir, 'comparison_table.csv'))
    print(f"\nComparison table saved to {metrics_dir}/comparison_table.csv")

    export_latex_table(
        comparison_df,
        os.path.join(tables_dir, 'table1_performance.tex'),
        caption='Performance comparison of all models on the thyroid test set.',
        label='tab:performance',
    )

    # ── 6. Ablation study ──
    print("\n" + "=" * 60)
    print("ABLATION STUDY")
    print("=" * 60)
    ablation_results = run_ablation(
        X_train_unbalanced, y_train_unbalanced,
        X_train_balanced, y_train_balanced,
        X_test, y_test,
    )
    ablation_df = compare_models(ablation_results)
    print(ablation_df.to_string())

    ablation_df.to_csv(os.path.join(metrics_dir, 'ablation_table.csv'))

    export_latex_table(
        ablation_df,
        os.path.join(tables_dir, 'table2_ablation.tex'),
        caption='Ablation study: contribution of each component.',
        label='tab:ablation',
    )

    # ── 7. Specialist contribution analysis ──
    print("\n" + "=" * 60)
    print("SPECIALIST CONTRIBUTION ANALYSIS")
    print("=" * 60)
    analysis = run_specialist_analysis(ensemble, X_test, y_test)

    print(f"Dominance counts: {analysis['dominance_counts']}")
    print(f"\nWeight statistics:\n{analysis['weight_stats'].to_string()}")
    print(f"\nReferral rate: {analysis['referral_count']}/{analysis['total_samples']} "
          f"({analysis['referral_rate']:.2%})")
    print(f"Accuracy on accepted samples: {analysis.get('accuracy_accepted', 'N/A')}")
    print(f"Accuracy on flagged samples:  {analysis.get('accuracy_flagged', 'N/A')}")

    # Save specialist analysis
    analysis_df = analysis['weight_stats'].copy()
    analysis_df.to_csv(os.path.join(metrics_dir, 'specialist_analysis.csv'))

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)

    return all_results, ablation_results, analysis


if __name__ == '__main__':
    main()

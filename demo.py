"""
DEMO SCRIPT: Showcase the Adaptive Multi-Specialist Ensemble system
by predicting thyroid disease for sample patients.

Run:  python demo.py
"""

import os
import sys
import numpy as np
import pandas as pd

# ── Setup ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.config import CONFIG
from src.models import SpecialistModel
from src.ensemble import AdaptiveEnsemble, calculate_uncertainty

# ═══════════════════════════════════════════════════════════════
# SAMPLE PATIENT DATA (3 patients for demonstration)
# These are pre-encoded numeric values matching the training format.
# ═══════════════════════════════════════════════════════════════

FEATURE_NAMES = [
    'age', 'sex', 'on_thyroxine', 'query_on_thyroxine',
    'on_antithyroid_medication', 'sick', 'pregnant', 'thyroid_surgery',
    'I131_treatment', 'query_hypothyroid', 'query_hyperthyroid', 'lithium',
    'goitre', 'tumor', 'hypopituitary', 'psych',
    'TSH_measured', 'TSH', 'T3_measured', 'T3',
    'TT4_measured', 'TT4', 'T4U_measured', 'T4U',
    'FTI_measured', 'FTI', 'referral_source',
]

SAMPLE_PATIENTS = {
    'Patient A (Healthy, age 35, Female)': {
        'age': 35, 'sex': 1, 'on_thyroxine': 0, 'query_on_thyroxine': 0,
        'on_antithyroid_medication': 0, 'sick': 0, 'pregnant': 0,
        'thyroid_surgery': 0, 'I131_treatment': 0, 'query_hypothyroid': 0,
        'query_hyperthyroid': 0, 'lithium': 0, 'goitre': 0, 'tumor': 0,
        'hypopituitary': 0, 'psych': 0,
        'TSH_measured': 1, 'TSH': 1.5, 'T3_measured': 1, 'T3': 2.0,
        'TT4_measured': 1, 'TT4': 120, 'T4U_measured': 1, 'T4U': 1.0,
        'FTI_measured': 1, 'FTI': 120, 'referral_source': 3,
    },
    'Patient B (Sick, age 61, Female - real case)': {
        'age': 61, 'sex': 1, 'on_thyroxine': 0, 'query_on_thyroxine': 0,
        'on_antithyroid_medication': 0, 'sick': 0, 'pregnant': 0,
        'thyroid_surgery': 0, 'I131_treatment': 0, 'query_hypothyroid': 0,
        'query_hyperthyroid': 0, 'lithium': 0, 'goitre': 0, 'tumor': 0,
        'hypopituitary': 0, 'psych': 0,
        'TSH_measured': 1, 'TSH': 0.04, 'T3_measured': 1, 'T3': 0.8,
        'TT4_measured': 1, 'TT4': 74, 'T4U_measured': 1, 'T4U': 0.75,
        'FTI_measured': 1, 'FTI': 99, 'referral_source': 3,
    },
    'Patient C (Borderline, age 45, Female)': {
        'age': 45, 'sex': 1, 'on_thyroxine': 0, 'query_on_thyroxine': 1,
        'on_antithyroid_medication': 0, 'sick': 0, 'pregnant': 0,
        'thyroid_surgery': 0, 'I131_treatment': 0, 'query_hypothyroid': 1,
        'query_hyperthyroid': 0, 'lithium': 0, 'goitre': 0, 'tumor': 0,
        'hypopituitary': 0, 'psych': 0,
        'TSH_measured': 1, 'TSH': 6.5, 'T3_measured': 1, 'T3': 1.4,
        'TT4_measured': 1, 'TT4': 75, 'T4U_measured': 1, 'T4U': 0.95,
        'FTI_measured': 1, 'FTI': 79, 'referral_source': 3,
    },
}


def divider(char='=', width=65):
    print(char * width)


def print_header(text):
    divider()
    print(f"  {text}")
    divider()


def predict_patient(ensemble, patient_name, patient_data):
    """Run the full ensemble prediction for one patient and display results."""

    X = pd.DataFrame([patient_data], columns=FEATURE_NAMES)

    print(f"\n{'':>2}Patient: {patient_name}")
    divider('-', 65)

    # ── Step 1: Individual specialist predictions ──
    print(f"\n  {'SPECIALIST':<22} {'P(Neg)':<10} {'P(Sick)':<10} {'Confidence':<12} {'Uncertainty':<12}")
    print(f"  {'-'*22} {'-'*10} {'-'*10} {'-'*12} {'-'*12}")

    specialist_proba = {}
    for key in ensemble.specialist_keys:
        model = ensemble.specialists[key]
        proba = model.predict_proba(X)[0]
        unc = calculate_uncertainty(proba)
        conf = 1.0 - unc
        specialist_proba[key] = proba
        label = model.name
        print(f"  {label:<22} {proba[0]:<10.4f} {proba[1]:<10.4f} {conf:<12.4f} {unc:<12.4f}")

    # ── Step 2: Adaptive weights ──
    _, details = ensemble.predict_proba(X, return_details=True)
    weights = details['weights'][0]

    print(f"\n  ADAPTIVE WEIGHTS (inversely proportional to uncertainty):")
    for i, key in enumerate(ensemble.specialist_keys):
        bar = '#' * int(weights[i] * 40)
        print(f"    {ensemble.specialists[key].name:<18} w = {weights[i]:.4f}  |{bar}")

    # ── Step 3: Ensemble fusion ──
    ens_proba = ensemble.predict_proba(X)[0]
    prediction = np.argmax(ens_proba)
    confidence = np.max(ens_proba)
    referral = confidence < ensemble.confidence_threshold
    label_map = {0: 'NEGATIVE (Healthy)', 1: 'SICK (Thyroid Disease)'}

    print(f"\n  ENSEMBLE FUSION:")
    print(f"    P(Negative) = {ens_proba[0]:.6f}")
    print(f"    P(Sick)     = {ens_proba[1]:.6f}")
    print(f"\n  *** FINAL PREDICTION: {label_map[prediction]} ***")
    print(f"      Confidence:    {confidence:.4f} ({confidence*100:.1f}%)")
    print(f"      Referral Flag: {'YES - Flag for human review' if referral else 'NO - Prediction accepted'}")

    return {
        'patient': patient_name,
        'prediction': label_map[prediction],
        'confidence': confidence,
        'referral': referral,
        'weights': weights,
    }


def demo_from_test_set(ensemble):
    """Also show predictions on 5 real test set samples."""
    X_test = pd.read_csv(os.path.join(CONFIG['PROCESSED_DATA_PATH'], 'X_test.csv'))
    y_test = pd.read_csv(os.path.join(CONFIG['PROCESSED_DATA_PATH'], 'y_test.csv')).squeeze()

    results_df = ensemble.predict(X_test, return_full=True)
    results_df['actual'] = y_test.values
    results_df['correct'] = results_df['prediction'] == results_df['actual']

    label_map = {0: 'Negative', 1: 'Sick'}

    print(f"\n  {'#':<4} {'Actual':<10} {'Predicted':<10} {'Confidence':<12} {'Referral':<10} {'Correct'}")
    print(f"  {'-'*4} {'-'*10} {'-'*10} {'-'*12} {'-'*10} {'-'*7}")

    # Show first 5
    for i in range(5):
        row = results_df.iloc[i]
        print(f"  {i+1:<4} {label_map[int(row['actual'])]:<10} "
              f"{label_map[int(row['prediction'])]:<10} "
              f"{row['confidence']:<12.4f} "
              f"{'YES' if row['referral_flag'] else 'NO':<10} "
              f"{'Y' if row['correct'] else 'N'}")

    # Overall stats
    total = len(results_df)
    correct = results_df['correct'].sum()
    print(f"\n  Overall Test Set: {correct}/{total} correct "
          f"({correct/total*100:.1f}% accuracy)")
    print(f"  Referrals flagged: {results_df['referral_flag'].sum()}/{total} "
          f"({results_df['referral_flag'].mean()*100:.1f}%)")


def main():
    print()
    print_header("ADAPTIVE MULTI-SPECIALIST ENSEMBLE - LIVE DEMO")
    print("  Thyroid Disease Diagnosis System")
    print("  Predicting thyroid disease for sample patients\n")

    # Load trained models
    print("  Loading trained specialist models...")
    specialists = {}
    for name in ['hormonal', 'clinical', 'generalist']:
        path = os.path.join(CONFIG['MODEL_PATH'], f'{name}_specialist.pkl')
        specialists[name] = SpecialistModel.load_model(path)

    ensemble = AdaptiveEnsemble(specialists)
    print("  Ensemble system ready.\n")

    # ── Part 1: Sample patient predictions ──
    print_header("PART 1: SAMPLE PATIENT PREDICTIONS")

    all_results = []
    for patient_name, patient_data in SAMPLE_PATIENTS.items():
        result = predict_patient(ensemble, patient_name, patient_data)
        all_results.append(result)
        print()

    # ── Summary table ──
    print_header("PREDICTION SUMMARY")
    print(f"\n  {'Patient':<45} {'Prediction':<25} {'Confidence':<12} {'Referral'}")
    print(f"  {'-'*45} {'-'*25} {'-'*12} {'-'*8}")
    for r in all_results:
        short_name = r['patient'].split('(')[0].strip()
        print(f"  {r['patient'][:45]:<45} {r['prediction']:<25} "
              f"{r['confidence']:<12.4f} {'YES' if r['referral'] else 'NO'}")

    # ── Part 2: Real test set samples ──
    print()
    print_header("PART 2: REAL TEST SET PREDICTIONS (first 5)")
    demo_from_test_set(ensemble)

    print()
    divider()
    print("  DEMO COMPLETE")
    divider()
    print()


if __name__ == '__main__':
    main()

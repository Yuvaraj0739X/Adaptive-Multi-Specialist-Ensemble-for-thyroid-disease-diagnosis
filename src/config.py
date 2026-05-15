"""
Centralized configuration for all hyperparameters, paths, and feature groups.
"""

import os

# Project root directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONFIG = {
    # ---- Paths ----
    'RAW_DATA_PATH': os.path.join(PROJECT_ROOT, 'data', 'raw', 'thyroid_data.csv'),
    'PROCESSED_DATA_PATH': os.path.join(PROJECT_ROOT, 'data', 'processed'),
    'MODEL_PATH': os.path.join(PROJECT_ROOT, 'models', 'checkpoints'),
    'RESULTS_PATH': os.path.join(PROJECT_ROOT, 'results'),
    'FIGURES_PATH': os.path.join(PROJECT_ROOT, 'figures'),
    'LOGS_PATH': os.path.join(PROJECT_ROOT, 'logs'),
    'TABLES_PATH': os.path.join(PROJECT_ROOT, 'results', 'tables'),
    'METRICS_PATH': os.path.join(PROJECT_ROOT, 'results', 'metrics'),
    'PAPER_PATH': os.path.join(PROJECT_ROOT, 'paper_materials'),

    # ---- Data Split ----
    'TEST_SIZE': 0.1,
    'RANDOM_STATE': 42,

    # ---- SMOTE-NC ----
    'SMOTE_K_NEIGHBORS': 5,
    'SMOTE_SAMPLING_STRATEGY': 'auto',

    # ---- LGBM Hyperparameters (identical for all 3 specialists) ----
    'N_ESTIMATORS': 300,
    'BOOSTING_TYPE': 'gbdt',
    'LEARNING_RATE': 0.05,
    'NUM_LEAVES': 31,
    'MAX_DEPTH': -1,
    'MIN_CHILD_SAMPLES': 20,
    'SUBSAMPLE': 0.8,
    'COLSAMPLE_BYTREE': 0.8,

    # ---- Ensemble ----
    'CONFIDENCE_THRESHOLD': 0.70,

    # ---- Target Column ----
    'TARGET_COLUMN': 'Class',

    # ---- Columns to Drop (useless — all values identical) ----
    'DROP_COLUMNS': ['TBG_measured', 'TBG'],

    # ---- Feature Groups ----
    'HORMONAL_FEATURES': [
        'TSH', 'T3', 'TT4', 'FTI', 'T4U',
        'TSH_measured', 'T3_measured', 'TT4_measured',
        'T4U_measured', 'FTI_measured',
    ],

    'CLINICAL_FEATURES': [
        'age', 'sex', 'on_thyroxine', 'query_on_thyroxine',
        'on_antithyroid_medication', 'sick', 'pregnant',
        'thyroid_surgery', 'I131_treatment', 'query_hypothyroid',
        'query_hyperthyroid', 'lithium', 'goitre', 'tumor',
        'hypopituitary', 'psych', 'referral_source',
    ],

    # ---- Categorical Columns (for SMOTE-NC & LGBM) ----
    'CATEGORICAL_COLUMNS': [
        'sex', 'on_thyroxine', 'query_on_thyroxine',
        'on_antithyroid_medication', 'sick', 'pregnant',
        'thyroid_surgery', 'I131_treatment', 'query_hypothyroid',
        'query_hyperthyroid', 'lithium', 'goitre', 'tumor',
        'hypopituitary', 'psych', 'referral_source',
        'TSH_measured', 'T3_measured', 'TT4_measured',
        'T4U_measured', 'FTI_measured',
    ],

    'CONTINUOUS_COLUMNS': [
        'age', 'TSH', 'T3', 'TT4', 'FTI', 'T4U',
    ],

    # ---- Visualization ----
    'FIGURE_DPI': 300,
    'FIGURE_FORMAT': 'png',
}


def get_lgbm_params():
    """Return LGBM hyperparameters as a dict ready for LGBMClassifier."""
    return {
        'n_estimators': CONFIG['N_ESTIMATORS'],
        'boosting_type': CONFIG['BOOSTING_TYPE'],
        'learning_rate': CONFIG['LEARNING_RATE'],
        'num_leaves': CONFIG['NUM_LEAVES'],
        'max_depth': CONFIG['MAX_DEPTH'],
        'min_child_samples': CONFIG['MIN_CHILD_SAMPLES'],
        'subsample': CONFIG['SUBSAMPLE'],
        'colsample_bytree': CONFIG['COLSAMPLE_BYTREE'],
        'random_state': CONFIG['RANDOM_STATE'],
        'n_jobs': -1,
        'verbose': -1,
    }

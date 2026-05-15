"""
Data cleaning, encoding, train-test splitting, and SMOTE-NC balancing pipeline.
"""

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTENC

from src.config import CONFIG
from src.data_loader import load_data, split_features_target


def handle_missing_values(df):
    """
    Impute missing values.
      - Continuous columns: mean imputation
      - Categorical columns: mode imputation
      - Binary measurement flags: fill with 0 (not measured)

    Args:
        df: DataFrame with NaN values.

    Returns:
        DataFrame with no missing values.
    """
    df = df.copy()

    continuous = [c for c in CONFIG['CONTINUOUS_COLUMNS'] if c in df.columns]
    categorical = [c for c in CONFIG['CATEGORICAL_COLUMNS'] if c in df.columns]

    # Convert continuous columns to numeric (they arrive as strings)
    for col in continuous:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Impute continuous with mean
    for col in continuous:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mean())

    # Impute categorical with mode
    for col in categorical:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    print(f"Missing values after imputation: {df.isna().sum().sum()}")
    return df


def encode_categorical(df):
    """
    Encode categorical features as integers.
      - Binary t/f columns: t->1, f->0
      - Sex (M/F): M->0, F->1
      - referral_source: label encoding with sorted categories

    Args:
        df: DataFrame with string categorical columns.

    Returns:
        DataFrame with all columns numeric.
    """
    df = df.copy()

    # Binary t/f columns
    binary_cols = [
        'on_thyroxine', 'query_on_thyroxine', 'on_antithyroid_medication',
        'sick', 'pregnant', 'thyroid_surgery', 'I131_treatment',
        'query_hypothyroid', 'query_hyperthyroid', 'lithium', 'goitre',
        'tumor', 'hypopituitary', 'psych',
        'TSH_measured', 'T3_measured', 'TT4_measured',
        'T4U_measured', 'FTI_measured',
    ]
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({'t': 1, 'f': 0}).astype(int)

    # Sex encoding
    if 'sex' in df.columns:
        df['sex'] = df['sex'].map({'M': 0, 'F': 1})
        # Fill any remaining NaN from '?' values with mode
        if df['sex'].isna().any():
            df['sex'] = df['sex'].fillna(df['sex'].mode()[0])
        df['sex'] = df['sex'].astype(int)

    # Referral source — label encoding with sorted categories
    if 'referral_source' in df.columns:
        categories = sorted(df['referral_source'].dropna().unique())
        cat_map = {cat: idx for idx, cat in enumerate(categories)}
        df['referral_source'] = df['referral_source'].map(cat_map)
        if df['referral_source'].isna().any():
            df['referral_source'] = df['referral_source'].fillna(df['referral_source'].mode()[0])
        df['referral_source'] = df['referral_source'].astype(int)

    print(f"Encoding complete. All dtypes numeric: {df.select_dtypes(include='object').shape[1] == 0}")
    return df


def get_categorical_indices(X):
    """
    Get column indices of categorical features in X for SMOTE-NC.

    Args:
        X: Feature DataFrame.

    Returns:
        List of integer indices for categorical columns.
    """
    cat_cols = [c for c in CONFIG['CATEGORICAL_COLUMNS'] if c in X.columns]
    return [X.columns.get_loc(c) for c in cat_cols]


def apply_smote_nc(X_train, y_train, categorical_indices):
    """
    Apply SMOTE-NC to balance the training set.

    Args:
        X_train: Training features (DataFrame or array).
        y_train: Training labels.
        categorical_indices: List of indices for categorical columns.

    Returns:
        Tuple of (X_balanced, y_balanced).
    """
    print(f"Before SMOTE-NC — Negative: {(y_train == 0).sum()}, Sick: {(y_train == 1).sum()}")

    smote_nc = SMOTENC(
        categorical_features=categorical_indices,
        sampling_strategy=CONFIG['SMOTE_SAMPLING_STRATEGY'],
        k_neighbors=CONFIG['SMOTE_K_NEIGHBORS'],
        random_state=CONFIG['RANDOM_STATE'],
    )

    X_balanced, y_balanced = smote_nc.fit_resample(X_train, y_train)

    print(f"After SMOTE-NC  — Negative: {(y_balanced == 0).sum()}, Sick: {(y_balanced == 1).sum()}")
    return X_balanced, y_balanced


def preprocess_pipeline(raw_path=None):
    """
    Complete preprocessing pipeline: load -> clean -> encode -> split -> balance.

    Args:
        raw_path: Path to raw CSV. Defaults to CONFIG['RAW_DATA_PATH'].

    Returns:
        Dict with keys:
            'X_train', 'X_test', 'y_train', 'y_test',
            'X_train_balanced', 'y_train_balanced',
            'feature_names', 'categorical_indices'
    """
    # 1. Load data
    df = load_data(raw_path)

    # 2. Handle missing values
    df = handle_missing_values(df)

    # 3. Encode categorical features
    target_col = CONFIG['TARGET_COLUMN']
    features_df = df.drop(columns=[target_col])
    features_df = encode_categorical(features_df)

    # Reconstruct full df with encoded features
    df = pd.concat([features_df, df[target_col]], axis=1)

    # 4. Split features and target
    X, y = split_features_target(df, target_col)

    # 5. Train-test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=CONFIG['TEST_SIZE'],
        random_state=CONFIG['RANDOM_STATE'],
        stratify=y,
    )

    print(f"Train: {X_train.shape[0]} samples, Test: {X_test.shape[0]} samples")

    # 6. Get categorical indices and apply SMOTE-NC on training set only
    cat_indices = get_categorical_indices(X_train)
    X_train_balanced, y_train_balanced = apply_smote_nc(X_train, y_train, cat_indices)

    # Convert balanced arrays back to DataFrame with column names
    if not isinstance(X_train_balanced, pd.DataFrame):
        X_train_balanced = pd.DataFrame(X_train_balanced, columns=X_train.columns)

    # 7. Save processed data to data/processed/
    processed_dir = CONFIG['PROCESSED_DATA_PATH']
    os.makedirs(processed_dir, exist_ok=True)

    X_train.to_csv(os.path.join(processed_dir, 'X_train.csv'), index=False)
    X_test.to_csv(os.path.join(processed_dir, 'X_test.csv'), index=False)
    y_train.to_csv(os.path.join(processed_dir, 'y_train.csv'), index=False)
    y_test.to_csv(os.path.join(processed_dir, 'y_test.csv'), index=False)
    X_train_balanced.to_csv(os.path.join(processed_dir, 'X_train_balanced.csv'), index=False)
    pd.Series(y_train_balanced, name='Class').to_csv(
        os.path.join(processed_dir, 'y_train_balanced.csv'), index=False
    )

    print(f"Processed data saved to: {processed_dir}")

    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'X_train_balanced': X_train_balanced,
        'y_train_balanced': y_train_balanced,
        'feature_names': list(X.columns),
        'categorical_indices': cat_indices,
    }

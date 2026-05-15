"""
Dataset loading and feature group identification.
"""

import pandas as pd
from src.config import CONFIG


def load_data(filepath=None):
    """
    Load the thyroid dataset from CSV.

    Args:
        filepath: Path to CSV file. Defaults to CONFIG['RAW_DATA_PATH'].

    Returns:
        DataFrame with '?' replaced by NaN and useless columns dropped.
    """
    if filepath is None:
        filepath = CONFIG['RAW_DATA_PATH']

    df = pd.read_csv(filepath)

    # Replace '?' with NaN for proper missing-value handling
    df.replace('?', pd.NA, inplace=True)

    # Drop useless columns (TBG_measured always 'f', TBG always '?')
    df.drop(columns=CONFIG['DROP_COLUMNS'], inplace=True, errors='ignore')

    print(f"Loaded dataset: {df.shape[0]} samples, {df.shape[1]} columns")
    return df


def get_feature_groups(df):
    """
    Identify hormonal, clinical, and all feature lists from the dataframe.

    Args:
        df: DataFrame (features only, no target column).

    Returns:
        Tuple of (hormonal_features, clinical_features, all_features)
        where each is a list of column names present in df.
    """
    available_cols = set(df.columns)

    hormonal = [f for f in CONFIG['HORMONAL_FEATURES'] if f in available_cols]
    clinical = [f for f in CONFIG['CLINICAL_FEATURES'] if f in available_cols]
    all_features = list(df.columns)

    print(f"Feature groups — Hormonal: {len(hormonal)}, "
          f"Clinical: {len(clinical)}, All: {len(all_features)}")

    return hormonal, clinical, all_features


def split_features_target(df, target_col=None):
    """
    Separate features (X) and target (y) from the dataframe.

    Args:
        df: Full DataFrame including target column.
        target_col: Name of the target column. Defaults to CONFIG['TARGET_COLUMN'].

    Returns:
        Tuple of (X, y) where y is encoded as int (negative=0, sick=1).
    """
    if target_col is None:
        target_col = CONFIG['TARGET_COLUMN']

    X = df.drop(columns=[target_col])
    y = df[target_col].map({'negative': 0, 'sick': 1}).astype(int)

    print(f"Target distribution — Negative: {(y == 0).sum()}, Sick: {(y == 1).sum()}")
    return X, y

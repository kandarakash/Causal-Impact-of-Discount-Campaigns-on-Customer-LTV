"""
src/preprocessing.py
--------------------
Feature engineering and data preparation for causal inference pipeline.

Key design choices:
  - Drops ground-truth columns (propensity_score, true_cate) before modeling
  - One-hot encodes categoricals
  - Scales continuous features (needed for some nuisance learners)
  - Returns consistent (X, T, Y) arrays for all downstream modules
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from typing import Tuple


# Columns to drop before modeling (would cause data leakage)
LEAKAGE_COLS = ["customer_id", "propensity_score", "true_cate"]
TREATMENT_COL = "discount_received"
OUTCOME_COL = "ltv_90d"

CATEGORICAL_COLS = ["customer_segment", "region", "age_bucket"]
CONTINUOUS_COLS = [
    "tenure_months", "num_orders", "avg_order_value",
    "days_since_last_order", "email_open_rate", "is_mobile_user",
]


def load_raw(path: str = "data/customers_raw.csv") -> pd.DataFrame:
    """Load raw dataset from CSV."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} rows from {path}")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features and clean the dataframe.
    """
    df = df.copy()

    # Recency × frequency interaction
    df["rfm_score"] = (
        (1 / (df["days_since_last_order"] + 1)) * df["num_orders"] * df["avg_order_value"]
    )

    # Log-transform skewed monetaries
    df["log_avg_order_value"] = np.log1p(df["avg_order_value"])
    df["log_num_orders"] = np.log1p(df["num_orders"])

    # Engagement proxy
    df["engagement_score"] = df["email_open_rate"] * (1 + df["is_mobile_user"])

    # LTV per tenure month (customer value density)
    df["ltv_per_month"] = df["ltv_90d"] / (df["tenure_months"] + 1)

    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical columns."""
    return pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=False)


def prepare_arrays(
    df: pd.DataFrame,
    scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """
    Prepare (X, T, Y) arrays for causal modeling.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered, encoded dataframe.
    scale : bool
        Whether to StandardScale X.

    Returns
    -------
    X : np.ndarray  [n_samples, n_features]
    T : np.ndarray  [n_samples]   (binary treatment)
    Y : np.ndarray  [n_samples]   (continuous outcome)
    feature_names : list[str]
    """
    df = df.copy()

    # Drop leakage columns
    drop_cols = [c for c in LEAKAGE_COLS if c in df.columns]
    drop_cols += [TREATMENT_COL, OUTCOME_COL, "ltv_per_month"]  # ltv_per_month leaks outcome
    df_features = df.drop(columns=drop_cols, errors="ignore")

    feature_names = list(df_features.columns)

    X = df_features.values.astype(np.float64)
    T = df[TREATMENT_COL].values.astype(np.float64)
    Y = df[OUTCOME_COL].values.astype(np.float64)

    if scale:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    print(f"Feature matrix: {X.shape}  |  Treatment rate: {T.mean():.1%}  |  Mean Y: ${Y.mean():.2f}")
    return X, T, Y, feature_names


def run_preprocessing(
    raw_path: str = "data/customers_raw.csv",
    out_path: str = "data/customers_processed.csv",
    scale: bool = False,  # save unscaled; scaling happens inside estimators
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """Full preprocessing pipeline. Saves processed CSV and returns arrays."""
    df = load_raw(raw_path)
    df = engineer_features(df)
    df = encode_categoricals(df)

    if out_path:
        # Save processed (before splitting into X/T/Y) for reproducibility
        save_df = df.drop(columns=[c for c in LEAKAGE_COLS if c in df.columns], errors="ignore")
        save_df.to_csv(out_path, index=False)
        print(f"Saved processed dataset → {out_path}")

    X, T, Y, feature_names = prepare_arrays(df, scale=scale)
    return X, T, Y, feature_names


if __name__ == "__main__":
    X, T, Y, feature_names = run_preprocessing()
    print(f"\nFeature list ({len(feature_names)}):")
    for f in feature_names:
        print(f"  {f}")

from __future__ import annotations

from typing import List, Tuple

import pandas as pd


def prepare_model_frame(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    """Build a feature matrix for the propensity model from real HCP baseline data only."""
    feature_cols = [
        "specialty",
        "region",
        "segment",
        "active_flag",
        "avg_nrx_pre",
        "avg_trx_pre",
        "avg_competitor_trx_pre",
        "nrx_trend_pre",
        "avg_rep_calls",
        "avg_emails",
        "avg_samples",
        "avg_other_events",
        "total_rep_calls",
        "total_emails",
        "total_samples",
        "total_other_events",
    ]

    model_df = df[feature_cols + ["treatment", "hcp_id"]].copy()
    for col in feature_cols:
        if col in model_df.select_dtypes(include=["object"]).columns:
            model_df[col] = model_df[col].fillna("Unknown")
        else:
            model_df[col] = model_df[col].fillna(model_df[col].median())

    feature_matrix = pd.get_dummies(model_df[feature_cols], columns=["specialty", "region", "segment"], dtype=float)
    target = model_df["treatment"].astype(int)
    return feature_matrix, target, feature_cols, list(feature_matrix.columns)


def build_model_columns(df: pd.DataFrame) -> List[str]:
    _, _, _, columns = prepare_model_frame(df)
    return columns

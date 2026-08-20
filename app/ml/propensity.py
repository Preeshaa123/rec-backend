from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


def fit_propensity_model(
    analysis_df: pd.DataFrame,
    feature_columns: List[str] | None = None,
) -> Dict[str, Any]:
    """Train the attendance propensity model and return fitted model, scores and key evaluation metrics."""
    if feature_columns is None:
        feature_columns = [c for c in analysis_df.columns if c not in {"hcp_id", "treatment", "outcome_delta_nrx", "outcome_delta_trx", "treatment_date"}]

    categorical = [c for c in ["specialty", "region", "segment"] if c in analysis_df.columns]
    model_df = analysis_df.copy()
    for col in categorical:
        model_df[col] = model_df[col].fillna("Unknown")
    for col in [
        c for c in feature_columns if c not in categorical and c not in {"hcp_id", "treatment", "outcome_delta_nrx", "outcome_delta_trx", "treatment_date"}
    ]:
        model_df[col] = model_df[col].fillna(model_df[col].median())

    x = model_df[feature_columns].copy()
    for col in categorical:
        if col in x.columns:
            x = pd.get_dummies(x, columns=[col], dtype=float)

    y = model_df["treatment"].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="auc",
        random_state=42,
    )
    model.fit(x_train, y_train)

    test_probs = model.predict_proba(x_test)[:, 1]
    auc = roc_auc_score(y_test, test_probs)
    brier = brier_score_loss(y_test, test_probs)

    full_model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="auc",
        random_state=42,
    )
    full_model.fit(x, y)

    full_scores = full_model.predict_proba(x)[:, 1]
    analysis_df = analysis_df.copy()
    analysis_df["propensity_score"] = full_scores

    feature_importance = pd.Series(full_model.feature_importances_, index=x.columns).sort_values(ascending=False)

    return {
        "model": full_model,
        "analysis_df": analysis_df,
        "feature_importance": feature_importance,
        "train_auc": float(auc),
        "brier_score": float(brier),
        "propensity_scores": full_scores,
    }


def propensity_score_summary(analysis_df: pd.DataFrame, treatment_col: str = "treatment") -> Dict[str, float]:
    treated = analysis_df.loc[analysis_df[treatment_col].eq(1), "propensity_score"]
    control = analysis_df.loc[analysis_df[treatment_col].eq(0), "propensity_score"]
    return {
        "treated_mean": float(treated.mean()),
        "treated_min": float(treated.min()),
        "treated_max": float(treated.max()),
        "control_mean": float(control.mean()),
        "control_min": float(control.min()),
        "control_max": float(control.max()),
    }

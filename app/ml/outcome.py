from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, KFold


def estimate_outcome_effect(matched_pairs: pd.DataFrame) -> Dict[str, Any]:
    """Estimate the ATT and a bootstrap confidence interval from matched pairs of treated vs control HCPs."""
    if matched_pairs.empty:
        return {
            "matched_pairs": matched_pairs,
            "att": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "effect_distribution": [],
        }

    effects = matched_pairs["ite_nrx"].astype(float).to_numpy()
    att = float(effects.mean())

    rng = np.random.default_rng(42)
    boot_means = []
    for _ in range(400):
        sample = rng.choice(effects, size=len(effects), replace=True)
        boot_means.append(float(sample.mean()))

    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])
    return {
        "matched_pairs": matched_pairs,
        "att": att,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "effect_distribution": [float(x) for x in effects],
    }


def fit_outcome_model(matched_pairs: pd.DataFrame, covariates: list[str]) -> Dict[str, Any]:
    """Fit a continuous outcome regression model for the matched dataset."""
    if matched_pairs.empty:
        return {"rmse": 0.0, "model": None}

    X = matched_pairs[covariates].copy()
    y = matched_pairs["treated_outcome"].astype(float) - matched_pairs["control_outcome"].astype(float)
    model = LinearRegression()
    cv = KFold(n_splits=min(5, len(matched_pairs)), shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring="neg_root_mean_squared_error")
    model.fit(X, y)
    return {
        "rmse": float(-scores.mean()),
        "model": model,
        "cv_scores": [float(v) for v in scores],
    }

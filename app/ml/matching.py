from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd


def compute_smd(df: pd.DataFrame, treatment_col: str, covariates: List[str]) -> pd.Series:
    """Compute standardized mean differences for each covariate."""
    treated = df.loc[df[treatment_col].eq(1), covariates]
    control = df.loc[df[treatment_col].eq(0), covariates]

    smd_values = []
    for cov in covariates:
        x_t = treated[cov].astype(float)
        x_c = control[cov].astype(float)
        mean_t = x_t.mean()
        mean_c = x_c.mean()
        var_t = x_t.var(ddof=1)
        var_c = x_c.var(ddof=1)
        pooled_var = np.sqrt((var_t + var_c) / 2.0)
        if pooled_var == 0 or np.isnan(pooled_var):
            smd = 0.0
        else:
            smd = (mean_t - mean_c) / pooled_var
        smd_values.append((cov, float(smd)))
    return pd.Series(dict(smd_values))


def match_by_propensity(
    analysis_df: pd.DataFrame,
    treatment_col: str = "treatment",
    score_col: str = "propensity_score",
    caliper: float = 0.10,
) -> pd.DataFrame:
    """One-to-one nearest-neighbor propensity-score matching without replacement."""
    treated = analysis_df.loc[analysis_df[treatment_col].eq(1)].copy()
    controls = analysis_df.loc[analysis_df[treatment_col].eq(0)].copy()
    used_controls = set()
    matched_pairs = []

    for _, treated_row in treated.sort_values(score_col).iterrows():
        candidates = controls.loc[~controls.index.isin(used_controls), [score_col]].copy()
        if candidates.empty:
            continue
        distances = (candidates[score_col] - treated_row[score_col]).abs()
        best_control_index = distances.idxmin()
        best_distance = float(distances.min())

        if best_distance <= caliper:
            matched_pairs.append(
                {
                    "treated_hcp_id": treated_row["hcp_id"],
                    "control_hcp_id": controls.loc[best_control_index, "hcp_id"],
                    "propensity_treated": float(treated_row[score_col]),
                    "propensity_control": float(controls.loc[best_control_index, score_col]),
                    "score_distance": best_distance,
                    "treated_outcome": float(treated_row["outcome_delta_nrx"]),
                    "control_outcome": float(controls.loc[best_control_index, "outcome_delta_nrx"]),
                }
            )
            used_controls.add(best_control_index)

    matched = pd.DataFrame(matched_pairs)
    if matched.empty:
        return matched

    matched["ite_nrx"] = matched["treated_outcome"] - matched["control_outcome"]
    return matched


def matching_balance_report(
    analysis_df: pd.DataFrame,
    matched_pairs: pd.DataFrame,
    treatment_col: str = "treatment",
    score_col: str = "propensity_score",
) -> pd.DataFrame:
    """Compute balance diagnostics before and after matching."""
    excluded = {"hcp_id", "treatment_date", "treatment", "propensity_score", "outcome_delta_nrx", "outcome_delta_trx"}
    covariates = [
        c for c in analysis_df.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(analysis_df[c])
    ]
    before = compute_smd(analysis_df, treatment_col, covariates)

    matched_for_balance = analysis_df.loc[
        analysis_df["hcp_id"].isin(matched_pairs["treated_hcp_id"].tolist() + matched_pairs["control_hcp_id"].tolist())
    ].copy()

    if matched_for_balance.empty:
        after = pd.Series(index=covariates, dtype=float)
    else:
        matched_for_balance["treatment"] = matched_for_balance["hcp_id"].isin(matched_pairs["treated_hcp_id"].tolist()).astype(int)
        after = compute_smd(matched_for_balance, "treatment", covariates)

    balance = pd.DataFrame({
        "covariate": before.index,
        "smd_before": before.values,
        "smd_after": [float(after.get(c, 0.0)) for c in before.index],
    })
    return balance

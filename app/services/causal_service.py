from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from app.ml.data_loader import build_hcp_outcome_frame, build_treatment_frame, dataset_summary, load_bronze_data
from app.ml.matching import match_by_propensity, matching_balance_report
from app.ml.outcome import estimate_outcome_effect, fit_outcome_model
from app.ml.preprocessing import prepare_model_frame
from app.ml.propensity import fit_propensity_model, propensity_score_summary


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def get_gold_dir() -> Path:
    return get_project_root() / "data" / "gold"


def get_compatibility_gold_dir() -> Path:
    return get_gold_dir()


def ensure_gold_dirs() -> List[Path]:
    dirs = [get_gold_dir()]
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def mirror_gold_artifacts(primary_dir: Path, secondary_dir: Path, filenames: List[str]) -> None:
    for filename in filenames:
        source = primary_dir / filename
        if not source.exists():
            continue
        target = secondary_dir / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())


class CausalService:
    def __init__(self):
        self._latest = None

    def run_pipeline(self) -> Dict[str, Any]:
        project_root = get_project_root()
        gold_dir = get_gold_dir()
        compatibility_dir = get_compatibility_gold_dir()
        ensure_gold_dirs()

        raw_data = load_bronze_data()
        profile_rows = []
        for name, frame in sorted(raw_data.items()):
            profile_rows.append(
                {
                    "dataset": name,
                    "rows": int(len(frame)),
                    "columns": ",".join(frame.columns),
                    "missing_columns": ",".join(sorted(frame.isna().sum()[frame.isna().sum() > 0].index.tolist())),
                }
            )
        data_profile = pd.DataFrame(profile_rows)
        write_csv(gold_dir / "data_profile.csv", data_profile)
        write_csv(compatibility_dir / "data_profile.csv", data_profile)

        treatment_frame = build_treatment_frame(raw_data)
        reference_date = treatment_frame["treatment_date"].median()
        analysis_df = build_hcp_outcome_frame(raw_data, treatment_frame, reference_date=reference_date)
        analysis_df = analysis_df.sort_values("hcp_id").reset_index(drop=True)

        _, _, raw_feature_columns, _ = prepare_model_frame(analysis_df)
        model_result = fit_propensity_model(analysis_df, feature_columns=raw_feature_columns)
        scored_df = model_result["analysis_df"].copy()
        scored_df["propensity_score"] = model_result["propensity_scores"]

        propensity_summary = propensity_score_summary(scored_df)
        propensity_scores = scored_df[["hcp_id", "treatment", "propensity_score"]].copy()
        write_csv(gold_dir / "propensity_scores.csv", propensity_scores)
        write_csv(compatibility_dir / "propensity_scores.csv", propensity_scores)

        model_report = {
            "model": "xgboost_binary_classifier",
            "roc_auc": float(model_result["train_auc"]),
            "brier_score": float(model_result["brier_score"]),
            "propensity_summary": propensity_summary,
            "feature_importance": {
                k: float(v) for k, v in model_result["feature_importance"].head(20).to_dict().items()
            },
            "project_root": str(project_root),
        }
        write_json(gold_dir / "propensity_model_report.json", model_report)
        write_json(compatibility_dir / "propensity_model_report.json", model_report)

        matched_pairs = match_by_propensity(scored_df, treatment_col="treatment", score_col="propensity_score", caliper=0.10)
        if matched_pairs.empty:
            raise ValueError("No valid propensity-score matches were found. Adjust the caliper or review the treatment/control overlap.")

        matched_pairs["ite_nrx"] = matched_pairs["treated_outcome"] - matched_pairs["control_outcome"]

        write_csv(gold_dir / "matched_cohort.csv", matched_pairs)
        write_csv(compatibility_dir / "matched_cohort.csv", matched_pairs)

        scored_df["iptw_weight"] = np.where(
            scored_df["treatment"].eq(1),
            1.0 / scored_df["propensity_score"].clip(1e-6, 1.0),
            1.0 / (1.0 - scored_df["propensity_score"]).clip(1e-6, 1.0),
        )
        weighted_cohort = scored_df[["hcp_id", "treatment", "propensity_score", "iptw_weight", "outcome_delta_nrx"]].copy()
        write_csv(gold_dir / "weighted_cohort.csv", weighted_cohort)
        write_csv(compatibility_dir / "weighted_cohort.csv", weighted_cohort)

        balance_before = matching_balance_report(scored_df, pd.DataFrame({"treated_hcp_id": [], "control_hcp_id": []}), treatment_col="treatment")
        balance_after = matching_balance_report(scored_df, matched_pairs, treatment_col="treatment")
        balance_df = balance_after[["covariate", "smd_after"]].copy()
        balance_df["smd_before"] = balance_before["smd_before"].to_numpy()
        balance_df = balance_df[["covariate", "smd_before", "smd_after"]]
        write_csv(gold_dir / "covariate_balance.csv", balance_df)
        write_csv(compatibility_dir / "covariate_balance.csv", balance_df)
        balance_report = {
            "balance_summary": {
                "n_covariates": int(len(balance_df)),
                "mean_abs_smd_before": float(np.abs(balance_df["smd_before"]).mean()),
                "mean_abs_smd_after": float(np.abs(balance_df["smd_after"]).mean()),
                "max_abs_smd_before": float(np.abs(balance_df["smd_before"]).max()),
                "max_abs_smd_after": float(np.abs(balance_df["smd_after"]).max()),
            },
            "covariates": balance_df.to_dict(orient="records"),
        }
        write_json(gold_dir / "balance_report.json", balance_report)
        write_json(compatibility_dir / "balance_report.json", balance_report)

        outcome_result = estimate_outcome_effect(matched_pairs)
        outcome_feature_cols = [
            c for c in ["propensity_treated", "propensity_control", "score_distance"]
            if c in matched_pairs.columns
        ]
        outcome_model = fit_outcome_model(matched_pairs, covariates=outcome_feature_cols)

        causal_estimates = pd.DataFrame(
            [
                {
                    "estimate_type": "ATT",
                    "value": float(outcome_result["att"]),
                    "ci_low": float(outcome_result["ci_low"]),
                    "ci_high": float(outcome_result["ci_high"]),
                    "matched_pairs": int(len(matched_pairs)),
                    "treated_n": int(matched_pairs["treated_hcp_id"].nunique()),
                    "control_n": int(matched_pairs["control_hcp_id"].nunique()),
                }
            ]
        )
        write_csv(gold_dir / "causal_effect_estimates.csv", causal_estimates)
        write_csv(compatibility_dir / "causal_effect_estimates.csv", causal_estimates)

        cate_estimates = matched_pairs[["treated_hcp_id", "control_hcp_id", "propensity_treated", "propensity_control", "score_distance", "treated_outcome", "control_outcome", "ite_nrx"]].copy()
        write_csv(gold_dir / "cate_estimates.csv", cate_estimates)
        write_csv(compatibility_dir / "cate_estimates.csv", cate_estimates)

        heterogeneous_effects = matched_pairs[["treated_hcp_id", "control_hcp_id", "ite_nrx"]].copy()
        heterogeneous_effects = heterogeneous_effects.rename(columns={"treated_hcp_id": "hcp_id", "control_hcp_id": "matched_control_hcp_id"})
        write_csv(gold_dir / "heterogeneous_effects.csv", heterogeneous_effects)
        write_csv(compatibility_dir / "heterogeneous_effects.csv", heterogeneous_effects)

        validation_rows = [{
            "dataset": "bronze",
            "n_total_hcp": int(len(analysis_df)),
            "n_treated": int((analysis_df["treatment"] == 1).sum()),
            "n_control": int((analysis_df["treatment"] == 0).sum()),
            "n_matched_pairs": int(len(matched_pairs)),
            "att": float(outcome_result["att"]),
            "ci_low": float(outcome_result["ci_low"]),
            "ci_high": float(outcome_result["ci_high"]),
            "propensity_auc": float(model_result["train_auc"]),
            "brier_score": float(model_result["brier_score"]),
            "outcome_model_rmse": float(outcome_model["rmse"]),
            "validation_status": "pass" if len(matched_pairs) > 0 else "fail",
        }]
        validation_df = pd.DataFrame(validation_rows)
        write_csv(gold_dir / "treatment_effect_validation.csv", validation_df)
        write_csv(compatibility_dir / "treatment_effect_validation.csv", validation_df)

        treatment_summary = pd.DataFrame(
            [
                {
                    "n_total_hcp": int(len(analysis_df)),
                    "n_treated": int((analysis_df["treatment"] == 1).sum()),
                    "n_control": int((analysis_df["treatment"] == 0).sum()),
                    "n_matched_pairs": int(len(matched_pairs)),
                    "matched_hcp_count": int(matched_pairs["treated_hcp_id"].nunique()),
                    "att": float(outcome_result["att"]),
                    "ci_low": float(outcome_result["ci_low"]),
                    "ci_high": float(outcome_result["ci_high"]),
                    "propensity_auc": float(model_result["train_auc"]),
                    "brier_score": float(model_result["brier_score"]),
                }
            ]
        )
        write_csv(gold_dir / "treatment_effect_summary.csv", treatment_summary)
        write_csv(compatibility_dir / "treatment_effect_summary.csv", treatment_summary)

        report = {
            "project_root": str(project_root),
            "gold_dir": str(gold_dir),
            "compatibility_gold_dir": str(compatibility_dir),
            "data_profile": data_profile.to_dict(orient="records"),
            "treatment_hcp_count": int((analysis_df["treatment"] == 1).sum()),
            "control_hcp_count": int((analysis_df["treatment"] == 0).sum()),
            "matched_hcp_count": int(matched_pairs["treated_hcp_id"].nunique()),
            "matched_pair_count": int(len(matched_pairs)),
            "propensity_auc": float(model_result["train_auc"]),
            "brier_score": float(model_result["brier_score"]),
            "att": float(outcome_result["att"]),
            "att_ci": [float(outcome_result["ci_low"]), float(outcome_result["ci_high"])],
            "effect_distribution": outcome_result["effect_distribution"],
            "top_attendance_factors": {
                key: float(value)
                for key, value in model_result["feature_importance"].head(10).to_dict().items()
            },
            "balance_summary": balance_report["balance_summary"],
            "validation": validation_df.to_dict(orient="records"),
            "matched_pairs": matched_pairs.to_dict(orient="records"),
            "output_files": [
                "data_profile.csv",
                "propensity_scores.csv",
                "propensity_model_report.json",
                "matched_cohort.csv",
                "weighted_cohort.csv",
                "covariate_balance.csv",
                "balance_report.json",
                "causal_effect_estimates.csv",
                "cate_estimates.csv",
                "heterogeneous_effects.csv",
                "treatment_effect_validation.csv",
                "treatment_effect_summary.csv",
                "causal_effect_report.json",
            ],
        }
        report_path = gold_dir / "causal_effect_report.json"
        compatibility_report_path = compatibility_dir / "causal_effect_report.json"
        write_json(report_path, report)
        write_json(compatibility_report_path, report)

        self._latest = report
        mirror_gold_artifacts(gold_dir, compatibility_dir, [
            "data_profile.csv",
            "propensity_scores.csv",
            "propensity_model_report.json",
            "matched_cohort.csv",
            "weighted_cohort.csv",
            "covariate_balance.csv",
            "balance_report.json",
            "causal_effect_estimates.csv",
            "cate_estimates.csv",
            "heterogeneous_effects.csv",
            "treatment_effect_validation.csv",
            "treatment_effect_summary.csv",
            "causal_effect_report.json",
        ])
        return report

    def get_latest(self) -> Dict[str, Any]:
        if self._latest is None:
            return self.run_pipeline()
        return self._latest

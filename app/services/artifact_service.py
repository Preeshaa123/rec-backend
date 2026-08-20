from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.causal_service import get_gold_dir


class ArtifactNotAvailable(FileNotFoundError):
    pass


class ArtifactService:
    def __init__(self, gold_dir: Path | None = None) -> None:
        self.gold_dir = gold_dir or get_gold_dir()

    def _path(self, filename: str) -> Path:
        path = self.gold_dir / filename
        if not path.exists():
            raise ArtifactNotAvailable(filename)
        return path

    def read_json(self, filename: str) -> dict[str, Any]:
        return json.loads(self._path(filename).read_text(encoding="utf-8"))

    def read_csv(self, filename: str) -> list[dict[str, Any]]:
        frame = pd.read_csv(self._path(filename))
        return frame.where(pd.notna(frame), None).to_dict(orient="records")

    def report(self) -> dict[str, Any]:
        return self.read_json("causal_effect_report.json")

    def summary(self) -> dict[str, Any]:
        report = self.report()
        return {
            "treatment_hcp_count": report["treatment_hcp_count"],
            "control_hcp_count": report["control_hcp_count"],
            "matched_hcp_count": report["matched_hcp_count"],
            "matched_pair_count": report["matched_pair_count"],
            "propensity_auc": report["propensity_auc"],
            "brier_score": report["brier_score"],
            "att": report["att"],
            "att_confidence_interval": report["att_ci"],
        }

    def hcp_effect(self, hcp_id: str) -> dict[str, Any] | None:
        scores = pd.read_csv(self._path("propensity_scores.csv"))
        hcp_rows = scores.loc[scores["hcp_id"].eq(hcp_id)]
        if hcp_rows.empty:
            return None

        result = hcp_rows.iloc[0].where(pd.notna(hcp_rows.iloc[0]), None).to_dict()
        matched = pd.read_csv(self._path("matched_cohort.csv"))
        treated_match = matched.loc[matched["treated_hcp_id"].eq(hcp_id)]
        control_match = matched.loc[matched["control_hcp_id"].eq(hcp_id)]
        if not treated_match.empty:
            row = treated_match.iloc[0]
            result.update({
                "matched": True,
                "matched_role": "treated",
                "matched_control_hcp_id": row["control_hcp_id"],
                "estimated_treatment_effect": row["ite_nrx"],
                "treated_outcome": row["treated_outcome"],
                "control_outcome": row["control_outcome"],
            })
        elif not control_match.empty:
            row = control_match.iloc[0]
            result.update({
                "matched": True,
                "matched_role": "control",
                "matched_treated_hcp_id": row["treated_hcp_id"],
                "estimated_treatment_effect": row["ite_nrx"],
                "treated_outcome": row["treated_outcome"],
                "control_outcome": row["control_outcome"],
            })
        else:
            result["matched"] = False
        return result

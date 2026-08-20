from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter

from app.services.causal_service import CausalService, get_gold_dir

router = APIRouter(prefix="/api/v1")
service = CausalService()


@router.get("/dataset-summary")
def dataset_summary() -> Dict[str, Any]:
    result = service.run_pipeline()
    return {"gold_dir": str(get_gold_dir()), "dataset_summary": result["data_profile"]}


@router.get("/report-path")
def report_path() -> Dict[str, Any]:
    report = get_gold_dir() / "causal_effect_report.json"
    return {"report_path": str(report), "exists": report.exists()}

from __future__ import annotations

from json import JSONDecodeError
from typing import Any, Callable

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from app.services.artifact_service import ArtifactNotAvailable, ArtifactService
from app.services.causal_service import CausalService, get_gold_dir

router = APIRouter(prefix="/api/v1/ml", tags=["causal ML"])
artifact_service = ArtifactService()
causal_service = CausalService()


class MLSummaryResponse(BaseModel):
    treatment_hcp_count: int
    control_hcp_count: int
    matched_hcp_count: int
    matched_pair_count: int
    propensity_auc: float
    brier_score: float
    att: float
    att_confidence_interval: list[float]


class PipelineRunResponse(BaseModel):
    status: str
    artifact_directory: str
    summary: MLSummaryResponse


def read_artifact(operation: str, loader: Callable[[], Any]):
    try:
        return loader()
    except (ArtifactNotAvailable, JSONDecodeError, KeyError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=f"{operation} is not available. Run the ML pipeline first.") from exc


@router.get("/summary", response_model=MLSummaryResponse, summary="Read causal ML summary metrics")
def ml_summary() -> MLSummaryResponse:
    return MLSummaryResponse(**read_artifact("Causal effect report", artifact_service.summary))


@router.get("/causal-effect", summary="Read the complete causal effect report")
def causal_effect() -> dict[str, Any]:
    return read_artifact("Causal effect report", artifact_service.report)


@router.get("/top-factors", summary="Read propensity-model attendance factors")
def top_factors() -> dict[str, Any]:
    report = read_artifact("Propensity model report", lambda: artifact_service.read_json("propensity_model_report.json"))
    return {"factors": report.get("feature_importance", report.get("top_attendance_factors", {}))}


@router.get("/heterogeneous-effects", summary="Read paginated CATE estimates")
def heterogeneous_effects(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    rows = read_artifact("CATE estimates", lambda: artifact_service.read_csv("cate_estimates.csv"))
    return {"total": len(rows), "limit": limit, "offset": offset, "items": rows[offset : offset + limit]}


@router.get("/balance", summary="Read covariate balance diagnostics")
def balance() -> dict[str, Any]:
    report = read_artifact("Balance report", lambda: artifact_service.read_json("balance_report.json"))
    rows = read_artifact("Covariate balance", lambda: artifact_service.read_csv("covariate_balance.csv"))
    return {"summary": report.get("balance_summary", {}), "covariates": rows}


@router.get("/hcp/{hcp_id}", summary="Read one HCP treatment effect")
def hcp_effect(hcp_id: str) -> dict[str, Any]:
    result = read_artifact("HCP treatment effects", lambda: artifact_service.hcp_effect(hcp_id))
    if result is None:
        raise HTTPException(status_code=404, detail=f"HCP '{hcp_id}' was not found in the generated propensity scores.")
    return result


@router.post("/run", response_model=PipelineRunResponse, summary="Run the existing causal ML pipeline")
def run_pipeline() -> PipelineRunResponse:
    try:
        causal_service.run_pipeline()
        return PipelineRunResponse(
            status="completed",
            artifact_directory=str(get_gold_dir()),
            summary=MLSummaryResponse(**artifact_service.summary()),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Causal ML pipeline failed: {exc}") from exc


@router.get("/dataset-summary", include_in_schema=False)
def dataset_summary() -> MLSummaryResponse:
    return ml_summary()


@router.post("/run-causal-pipeline", response_model=PipelineRunResponse, include_in_schema=False)
def run_causal_pipeline() -> PipelineRunResponse:
    return run_pipeline()

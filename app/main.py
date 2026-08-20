from fastapi import FastAPI

from app.api.routes_ml import router as ml_router

app = FastAPI(
    title="REC Causal ML Backend",
    description="Backend API for HCP speaker program causal analysis",
    version="1.0.0",
)

app.include_router(ml_router)


@app.get("/api/v1/health")
def health_check():
    return {"status": "healthy"}
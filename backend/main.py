
from fastapi import FastAPI

from backend.config import settings
from backend.api.upload import router as upload_router
from backend.api.analyze import router as analyze_router
from backend.api.report import router as report_router

app = FastAPI(
    title="Autonomous AI Data Analyst",
    description="Multi-Agent AI system for autonomous CSV analysis.",
    version="1.0.0"
)

app.include_router(upload_router)
app.include_router(analyze_router)
app.include_router(report_router)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "application": "Autonomous AI Data Analyst",
        "model": settings.gemini_model
    }

from __future__ import annotations

from fastapi import FastAPI

from .preprocessing.router import router as preprocessing_router

app = FastAPI(
    title="Project Insights v1 API",
    version="0.1.0",
    description=(
        "Video preprocessing pipeline: keyframes, embeddings, and Azure storage management."
    ),
)

app.include_router(preprocessing_router)


@app.get("/health", tags=["system"])
async def health() -> dict[str, str]:
    """Simple readiness probe."""
    return {"status": "ok"}

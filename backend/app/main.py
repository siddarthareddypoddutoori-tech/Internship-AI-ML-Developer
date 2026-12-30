"""FastAPI REST API for the Doubt Router ML backend.

Run locally from `backend/`:
    uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.router import MODEL_PATH, TOPIC_ORDER, route_with_details
from src.train import (
    CONFUSION_MATRIX_PATH,
    METRICS_PATH,
    MODEL_COMPARISON_PATH,
    train_and_evaluate,
)


def _ensure_artifacts() -> None:
    """Guarantee trained model, metrics, and plots exist at startup."""
    if not (
        MODEL_PATH.exists()
        and METRICS_PATH.exists()
        and CONFUSION_MATRIX_PATH.exists()
        and MODEL_COMPARISON_PATH.exists()
    ):
        train_and_evaluate()


@asynccontextmanager
async def lifespan(_: FastAPI):
    _ensure_artifacts()
    yield


app = FastAPI(
    title="Doubt Router API",
    description="Routes student doubts into Python basics, DSA, or Aptitude using TF-IDF + Logistic Regression.",
    version="1.0.0",
    lifespan=lifespan,
)

raw_origins = os.getenv("ALLOWED_ORIGINS", "*")
allowed_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RouteRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Student doubt text to classify.")


class TermContribution(BaseModel):
    term: str
    weight: float


class RouteResponse(BaseModel):
    question: str
    topic: str
    confidence: float
    probabilities: dict[str, float]
    top_terms: list[TermContribution]
    known_vocabulary_match: bool


class BatchRouteRequest(BaseModel):
    questions: list[str] = Field(..., min_length=1, max_length=200)


class BatchRouteResponse(BaseModel):
    results: list[RouteResponse]


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "doubt-router-backend",
        "status": "ok",
        "topics": TOPIC_ORDER,
        "docs": "/docs",
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/route", response_model=RouteResponse)
def route_question(payload: RouteRequest) -> RouteResponse:
    try:
        result = route_with_details(payload.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return RouteResponse(**result)


@app.post("/route/batch", response_model=BatchRouteResponse)
def route_batch(payload: BatchRouteRequest) -> BatchRouteResponse:
    results: list[RouteResponse] = []
    for raw_q in payload.questions:
        cleaned = raw_q.strip()
        if not cleaned:
            continue
        try:
            results.append(RouteResponse(**route_with_details(cleaned)))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not results:
        raise HTTPException(status_code=400, detail="Provide at least one non-empty question.")

    return BatchRouteResponse(results=results)


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    _ensure_artifacts()
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/metrics/confusion-matrix")
def get_confusion_matrix() -> FileResponse:
    _ensure_artifacts()
    return FileResponse(CONFUSION_MATRIX_PATH, media_type="image/png")


@app.get("/metrics/model-comparison")
def get_model_comparison() -> FileResponse:
    _ensure_artifacts()
    return FileResponse(MODEL_COMPARISON_PATH, media_type="image/png")

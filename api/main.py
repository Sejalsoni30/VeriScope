"""FastAPI backend for VeriScope (Step 13).

Endpoints:
    - GET  /health           -> service status & loaded model backends
    - POST /predict          -> classify pasted news text + highlights + fact-checks
    - POST /predict_url      -> extract article URL safely + classify + fact-checks
    - GET  /feed             -> list scored live RSS items (filterable by label/source)
    - POST /feed/refresh     -> trigger an immediate RSS pull & scoring cycle
    - POST /feedback         -> record user correct/incorrect feedback in SQLite
    - GET  /metrics/summary  -> aggregate prediction/feedback/feed statistics

Run locally:
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import os
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    FeedResponse,
    PredictResponse,
    PredictTextRequest,
    PredictUrlRequest,
)
from veriscope.factcheck import search_fact_checks
from veriscope.feed_monitor import refresh_feed_once
from veriscope.inference import ASSISTIVE_DISCLAIMER, VeriScopePredictor
from veriscope.storage import VeriScopeStore
from veriscope.url_extract import extract_article_from_url

load_dotenv()
logger = logging.getLogger(__name__)


def create_app(
    predictor: VeriScopePredictor | None = None,
    store: VeriScopeStore | None = None,
) -> FastAPI:
    """Application factory supporting dependency injection for clean pytest testing."""
    app = FastAPI(
        title="VeriScope API",
        version="1.0.0",
        description=(
            "Real-time assistive misinformation analysis API with calibrated "
            "UNCERTAIN abstention, explainability, Google Fact Check lookup, "
            "and live RSS monitoring."
        ),
    )

    origins_env = os.getenv("CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501")
    allowed_origins = origins_env.split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in allowed_origins if o.strip()],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    app.state.predictor = predictor
    app.state.store = store

    def _get_predictor() -> VeriScopePredictor:
        if app.state.predictor is None:
            app.state.predictor = VeriScopePredictor()
        return app.state.predictor

    def _get_store() -> VeriScopeStore:
        if app.state.store is None:
            app.state.store = VeriScopeStore()
        return app.state.store

    @app.get("/health")
    def health() -> dict[str, Any]:
        pred = _get_predictor()
        return {
            "status": "ok",
            "en_backend": pred.en_backend,
            "multi_backend": pred.multi_backend,
            "uncertain_threshold": pred.uncertain_threshold,
            "disclaimer": ASSISTIVE_DISCLAIMER,
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict_text(payload: PredictTextRequest) -> PredictResponse:
        pred_engine = _get_predictor()
        db = _get_store()

        try:
            result = pred_engine.predict(
                text=payload.text,
                include_explanation=payload.include_explanation,
                explain_method=payload.explain_method,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        fact_checks = None
        if payload.include_fact_checks:
            lang = "hi" if result["language"] == "hi" else "en"
            fact_checks = search_fact_checks(payload.text, language_code=lang)

        pred_id = db.log_prediction(
            input_type="text",
            text_preview=payload.text[:500],
            result=result,
        )

        return PredictResponse(
            prediction_id=pred_id,
            fact_checks=fact_checks,
            **result,
        )

    @app.post("/predict_url", response_model=PredictResponse)
    def predict_url(payload: PredictUrlRequest) -> PredictResponse:
        pred_engine = _get_predictor()
        db = _get_store()

        try:
            article = extract_article_from_url(str(payload.url))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.warning("URL extraction failed for %s: %s", payload.url, exc)
            raise HTTPException(
                status_code=502, detail="Failed to fetch or extract article URL."
            ) from exc

        combined = (
            f"{article['title']}. {article['text']}".strip()
            if article["title"]
            else article["text"]
        )
        result = pred_engine.predict(
            text=combined,
            include_explanation=payload.include_explanation,
            explain_method=payload.explain_method,
        )

        fact_checks = None
        if payload.include_fact_checks:
            query_source = article["title"] or article["text"]
            lang = "hi" if result["language"] == "hi" else "en"
            fact_checks = search_fact_checks(query_source, language_code=lang)

        pred_id = db.log_prediction(
            input_type="url",
            source_url=article["url"],
            text_preview=combined[:500],
            result=result,
        )

        return PredictResponse(
            prediction_id=pred_id,
            source_url=article["url"],
            article_title=article["title"] or None,
            fact_checks=fact_checks,
            **result,
        )

    @app.get("/feed", response_model=FeedResponse)
    def get_feed(
        limit: int = Query(default=50, ge=1, le=500),
        label: str | None = Query(default=None, pattern="^(REAL|FAKE|UNCERTAIN)$"),
        source: str | None = Query(default=None, max_length=100),
    ) -> FeedResponse:
        db = _get_store()
        items = db.list_feed_items(limit=limit, label_filter=label, source_filter=source)
        return FeedResponse(
            items=items,
            total_returned=len(items),
            stats=db.summary_stats(),
            disclaimer=ASSISTIVE_DISCLAIMER,
        )

    @app.post("/feed/refresh")
    def refresh_feed(max_per_feed: int = Query(default=10, ge=1, le=30)) -> dict[str, Any]:
        stats = refresh_feed_once(
            predictor=_get_predictor(),
            store=_get_store(),
            max_per_feed=max_per_feed,
        )
        return {"status": "ok", **stats}

    @app.post("/feedback", response_model=FeedbackResponse)
    def submit_feedback(payload: FeedbackRequest) -> FeedbackResponse:
        db = _get_store()
        try:
            fb_id = db.log_feedback(
                prediction_id=payload.prediction_id,
                is_correct=payload.is_correct,
                user_label=payload.user_label,
                comment=payload.comment,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FeedbackResponse(feedback_id=fb_id, prediction_id=payload.prediction_id)

    @app.get("/metrics/summary")
    def metrics_summary() -> dict[str, Any]:
        return _get_store().summary_stats()

    return app


app = create_app()

"""Pydantic v2 request and response schemas for the VeriScope FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl


class TokenHighlight(BaseModel):
    token: str
    weight: float
    direction: Literal["REAL", "FAKE"]


class FactCheckMatch(BaseModel):
    claim_text: str = ""
    claimant: str = ""
    publisher_name: str = ""
    publisher_site: str = ""
    title: str = ""
    rating: str = ""
    url: str = ""
    review_date: str = ""


class FactCheckPayload(BaseModel):
    status: str
    query: str
    matches: list[FactCheckMatch] = Field(default_factory=list)
    message: str | None = None


class PredictTextRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=20000, description="News text or headline.")
    include_explanation: bool = True
    explain_method: Literal["auto", "lime", "shap"] = "auto"
    include_fact_checks: bool = True


class PredictUrlRequest(BaseModel):
    url: HttpUrl
    include_explanation: bool = True
    explain_method: Literal["auto", "lime", "shap"] = "auto"
    include_fact_checks: bool = True


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    prediction_id: int
    label: Literal["REAL", "FAKE", "UNCERTAIN"]
    confidence: float
    prob_real: float
    prob_fake: float
    uncertain_threshold: float
    language: str
    model_backend: str
    explainer: str
    highlights: list[TokenHighlight] = Field(default_factory=list)
    cleaned_preview: str
    source_url: str | None = None
    article_title: str | None = None
    fact_checks: FactCheckPayload | None = None
    disclaimer: str


class FeedbackRequest(BaseModel):
    prediction_id: int = Field(..., ge=1)
    is_correct: bool
    user_label: Literal["REAL", "FAKE", "UNCERTAIN"] | None = None
    comment: str | None = Field(default=None, max_length=500)


class FeedbackResponse(BaseModel):
    feedback_id: int
    prediction_id: int
    status: str = "recorded"


class FeedItem(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    id: int
    source_name: str
    title: str
    url: str
    published_at: str | None = ""
    fetched_at: str
    label: Literal["REAL", "FAKE", "UNCERTAIN"]
    confidence: float
    prob_fake: float
    language: str
    model_backend: str


class FeedResponse(BaseModel):
    items: list[FeedItem]
    total_returned: int
    stats: dict[str, Any]
    disclaimer: str

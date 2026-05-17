from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


class Detection(BaseModel):
    label: str
    score: float = Field(ge=0.0, le=1.0)
    bbox: list[int] = Field(description="[x1, y1, x2, y2]")
    area: Optional[float] = None
    source: str = "cv"


class CLIPPrediction(BaseModel):
    label: str
    prompt: str
    score: float = Field(ge=0.0, le=1.0)


class DefectSummary(BaseModel):
    is_defective: bool
    top_label: str
    confidence: float
    count: int
    locations: list[str]


class InspectionResult(BaseModel):
    image_name: str
    question: Optional[str]
    final_answer: str
    defect_summary: DefectSummary
    detections: list[Detection]
    clip_predictions: list[CLIPPrediction]
    vqa_answer: Optional[str] = None
    recommendation: str
    metadata: dict[str, Any] = Field(default_factory=dict)

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class Verdict(str, Enum):
    LOW = "LOW_RISK"
    MEDIUM = "MEDIUM_RISK"
    HIGH = "HIGH_RISK"


class Signal(BaseModel):
    name: str
    value: float
    detail: str


class AudioAnalysisResult(BaseModel):
    modality: str = "audio"
    synthetic_confidence: float = Field(ge=0.0, le=1.0)
    rubric_points: float
    rubric_weight: float = 250.0
    signals: List[Signal]
    summary: str


class VideoAnalysisResult(BaseModel):
    modality: str = "video"
    synthetic_confidence: float = Field(ge=0.0, le=1.0)
    rubric_points: float
    rubric_weight: float = 450.0
    signals: List[Signal]
    summary: str


class TextAnalysisResult(BaseModel):
    modality: str = "text"
    synthetic_confidence: float = Field(ge=0.0, le=1.0)
    rubric_points: float
    rubric_weight: float = 100.0
    signals: List[Signal]
    summary: str


class FinancialContext(BaseModel):
    is_financial_request: bool = False
    amount_usd: Optional[float] = None
    destination_note: Optional[str] = None


class TextAnalysisRequest(BaseModel):
    baseline_messages: List[str]
    suspect_messages: List[str]


class MeetingRiskReport(BaseModel):
    verdict: Verdict
    total_score: float
    max_possible_score: float
    risk_ratio: float
    audio: Optional[AudioAnalysisResult] = None
    video: Optional[VideoAnalysisResult] = None
    text: Optional[TextAnalysisResult] = None
    financial_context: Optional[FinancialContext] = None
    alert_message: str
    recommended_actions: List[str]

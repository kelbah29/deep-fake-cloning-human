import json
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.analysis.audio import analyze_audio_bytes
from app.analysis.text import analyze_text
from app.analysis.video import analyze_video_bytes
from app.risk_engine import build_report
from app.schemas import (
    AudioAnalysisResult,
    FinancialContext,
    MeetingRiskReport,
    TextAnalysisRequest,
    TextAnalysisResult,
    VideoAnalysisResult,
)

router = APIRouter(prefix="/api/analyze", tags=["analyze"])


@router.post("/audio", response_model=AudioAnalysisResult)
async def analyze_audio(file: UploadFile = File(...)) -> AudioAnalysisResult:
    data = await file.read()
    try:
        return analyze_audio_bytes(data)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not analyze audio: {exc}") from exc


@router.post("/video", response_model=VideoAnalysisResult)
async def analyze_video(file: UploadFile = File(...)) -> VideoAnalysisResult:
    data = await file.read()
    suffix = "." + file.filename.rsplit(".", 1)[-1] if file.filename and "." in file.filename else ".mp4"
    try:
        return analyze_video_bytes(data, suffix=suffix)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not analyze video: {exc}") from exc


@router.post("/text", response_model=TextAnalysisResult)
async def analyze_text_endpoint(request: TextAnalysisRequest) -> TextAnalysisResult:
    if not request.baseline_messages or not request.suspect_messages:
        raise HTTPException(status_code=400, detail="baseline_messages and suspect_messages must both be non-empty.")
    return analyze_text(request.baseline_messages, request.suspect_messages)


@router.post("/meeting", response_model=MeetingRiskReport)
async def analyze_meeting(
    audio_file: Optional[UploadFile] = File(None),
    video_file: Optional[UploadFile] = File(None),
    text_payload: Optional[str] = Form(None),
    financial_context: Optional[str] = Form(None),
) -> MeetingRiskReport:
    audio_result = None
    video_result = None
    text_result = None

    if audio_file is not None:
        data = await audio_file.read()
        audio_result = analyze_audio_bytes(data)

    if video_file is not None:
        data = await video_file.read()
        suffix = "." + video_file.filename.rsplit(".", 1)[-1] if video_file.filename and "." in video_file.filename else ".mp4"
        video_result = analyze_video_bytes(data, suffix=suffix)

    if text_payload:
        try:
            parsed = json.loads(text_payload)
            text_request = TextAnalysisRequest(**parsed)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid text_payload JSON: {exc}") from exc
        text_result = analyze_text(text_request.baseline_messages, text_request.suspect_messages)

    if audio_result is None and video_result is None and text_result is None:
        raise HTTPException(status_code=400, detail="Provide at least one of audio_file, video_file, or text_payload.")

    fin_context = None
    if financial_context:
        try:
            fin_context = FinancialContext(**json.loads(financial_context))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid financial_context JSON: {exc}") from exc

    return build_report(audio=audio_result, video=video_result, text=text_result, financial_context=fin_context)

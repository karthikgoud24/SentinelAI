"""
FastAPI application exposing the Fraud Detection Engine.

Run:
    uvicorn app.api.main:app --reload --port 8000

Endpoints:
    POST /predict                    -> analyze raw text (SMS/WhatsApp/email body/etc.)
    POST /predict/image              -> OCR an image then analyze
    POST /predict/pdf                -> extract PDF text then analyze
    POST /predict/currency           -> detect counterfeit currency from image
    GET  /health
"""
import os
import tempfile
import threading

for _thread_env in (
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ.setdefault(_thread_env, "1")

import cv2
import numpy as np
import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from pathlib import Path

from app.preprocessing.clean import normalize_text, clean_for_model, extract_entities
from app.rule_engine.rules import evaluate_rules
from app.ml.model import FraudClassifier
from app.risk_engine.scoring import compute_risk
from app.api.db import record_scan, get_scan_history, get_latest_alerts, get_latest_news, seed_alerts_and_news

app = FastAPI(
    title="AI Fraud Detection & Currency Detection Engine",
    description="Multimodal fraud & counterfeit currency detection API",
    version="0.2.0",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "https://sentinelai-frontend-nu.vercel.app,"
            "http://localhost:5173,"
            "http://127.0.0.1:5173,"
            "http://localhost:3000,"
            "http://127.0.0.1:3000",
        ).split(",")
        if origin.strip()
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


classifier = FraudClassifier()
_currency_tracker = None
_currency_tracker_error: str | None = None
_currency_lock = threading.Lock()
_currency_inference_url = os.getenv("CURRENCY_INFERENCE_URL", "").rstrip("/")
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_UPLOAD_MB", "10")) * 1024 * 1024
MAX_PDF_BYTES = int(os.getenv("MAX_PDF_UPLOAD_MB", "20")) * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


class TextRequest(BaseModel):
    text: str = Field(..., description="Raw message text to analyze", min_length=1)
    channel: str = Field(default="sms", description="sms | whatsapp | email | social | other")


class AnalysisResponse(BaseModel):
    risk_score: int
    threat_level: str
    fraud_probability: float
    suggested_action: str
    reasons: list
    matched_signals: list
    extracted_entities: dict
    rule_score: float
    ml_score: float
    ml_model_ready: bool


class CurrencyDetectionResponse(BaseModel):
    status: str
    currency_status: str = Field(..., description="REAL or FAKE")
    fake_probability: float
    real_probability: float
    confidence_percentage: float
    recommendation: str
    details: dict
    bbox: list | None = None


class CurrencyAnalyzeResponse(BaseModel):
    verdict: str
    confidence: float
    authentic_probability: float
    counterfeit_probability: float
    recommendation: str


class MessageAnalyzeResponse(AnalysisResponse):
    pass


def _get_currency_tracker():
    global _currency_tracker, _currency_tracker_error
    if _currency_inference_url:
        return None
    if _currency_tracker is not None:
        return _currency_tracker
    if not os.getenv("CURRENCY_MODEL_ENABLED", "true").lower() in {"1", "true", "yes", "on"}:
        _currency_tracker_error = "Currency model loading is disabled by CURRENCY_MODEL_ENABLED."
        return None
    with _currency_lock:
        if _currency_tracker is None:
            try:
                from app.currency_detection.live_pipeline import LiveCurrencyTracker

                tracker = LiveCurrencyTracker()
                if not tracker.classifier.is_ready():
                    raise RuntimeError("Currency model weights could not be loaded.")
                _currency_tracker = tracker
                _currency_tracker_error = None
            except Exception as exc:
                _currency_tracker_error = str(exc)
    return _currency_tracker


def _validate_image_upload(file: UploadFile, max_bytes: int = MAX_IMAGE_BYTES) -> None:
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()
    content_type = (file.content_type or "").lower()
    if suffix not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Unsupported image type. Please upload JPEG, PNG, or WebP.")
    if content_type and content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported image type. Please upload JPEG, PNG, or WebP.")


async def _read_limited_upload(file: UploadFile, max_bytes: int) -> bytes:
    contents = await file.read(max_bytes + 1)
    if not contents:
        raise HTTPException(status_code=400, detail="Empty upload received.")
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Upload exceeds the {max_bytes // (1024 * 1024)} MB limit.",
        )
    return contents


async def _relay_currency_upload(path: str, file: UploadFile, contents: bytes) -> dict:
    if not _currency_inference_url:
        raise HTTPException(status_code=503, detail="Currency inference service is not configured.")
    url = f"{_currency_inference_url}{path}"
    timeout = httpx.Timeout(float(os.getenv("CURRENCY_INFERENCE_TIMEOUT_SECONDS", "30")))
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            response = await client.post(
                url,
                files={"file": (file.filename or "upload.image", contents, file.content_type or "image/jpeg")},
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            try:
                detail = exc.response.json().get("detail", "Currency inference service rejected the request.")
            except Exception:
                detail = "Currency inference service rejected the request."
            raise HTTPException(status_code=exc.response.status_code, detail=detail) from exc
        except httpx.RequestError as exc:
            raise HTTPException(status_code=503, detail="Currency inference service is temporarily unavailable.") from exc


def _decode_image(contents: bytes) -> np.ndarray:
    frame_array = np.frombuffer(contents, dtype=np.uint8)
    frame = cv2.imdecode(frame_array, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Unable to decode uploaded image.")
    return frame


def analyze_text(raw_text: str) -> AnalysisResponse:
    if not raw_text or not raw_text.strip():
        raise HTTPException(status_code=400, detail="No text content to analyze.")

    normalized = normalize_text(raw_text)
    cleaned = clean_for_model(normalized)
    entities = extract_entities(normalized)

    rule_result = evaluate_rules(cleaned)
    ml_score = classifier.predict_proba(cleaned) if classifier.is_ready() else rule_result.rule_score

    verdict = compute_risk(
        rule_score=rule_result.rule_score,
        ml_score=ml_score,
        category_hits=rule_result.category_hits,
        matched_signals=rule_result.matched_signals,
    )

    return AnalysisResponse(
        risk_score=verdict.risk_score,
        threat_level=verdict.threat_level,
        fraud_probability=verdict.fraud_probability,
        suggested_action=verdict.suggested_action,
        reasons=verdict.reasons,
        matched_signals=verdict.matched_signals,
        extracted_entities=entities.__dict__,
        rule_score=verdict.rule_score,
        ml_score=verdict.ml_score,
        ml_model_ready=classifier.is_ready(),
    )


@app.get("/health")
def health():
    if _currency_inference_url:
        currency_status = "delegated-not-checked"
        currency_ready = False
    elif _currency_tracker is not None:
        currency_status = "ready"
        currency_ready = True
    elif _currency_tracker_error:
        currency_status = "error"
        currency_ready = False
    else:
        currency_status = "lazy-not-loaded"
        currency_ready = False
    return {
        "status": "ok",
        "ml_model_ready": classifier.is_ready(),
        "currency_model_ready": currency_ready,
        "currency_model_status": currency_status,
    }


@app.get("/", include_in_schema=False)
def root():
    static_file = Path(__file__).resolve().parent / "static" / "index.html"
    return FileResponse(static_file)


@app.post("/predict", response_model=AnalysisResponse)
def predict_text(payload: TextRequest):
    result = analyze_text(payload.text)
    record_scan(
        scan_type="message",
        source=payload.channel,
        verdict=None,
        threat_level=result.threat_level,
        confidence=float(result.fraud_probability),
        payload={"text": payload.text, "channel": payload.channel},
        result=result.model_dump(),
    )
    return result


@app.post("/api/message/analyze", response_model=MessageAnalyzeResponse)
def api_message_analyze(payload: TextRequest):
    result = analyze_text(payload.text)
    record_scan(
        scan_type="message",
        source=payload.channel,
        verdict=None,
        threat_level=result.threat_level,
        confidence=float(result.fraud_probability),
        payload={"text": payload.text, "channel": payload.channel},
        result=result.model_dump(),
    )
    return result


@app.post("/predict/image", response_model=AnalysisResponse)
async def predict_image(file: UploadFile = File(...)):
    _validate_image_upload(file)
    contents = await _read_limited_upload(file, MAX_IMAGE_BYTES)
    try:
        from app.ocr.extract import extract_text_from_image
    except ModuleNotFoundError as exc:
        raise HTTPException(status_code=500, detail="OCR dependencies are not installed.") from exc

    suffix = Path(file.filename or "upload").suffix.lower() or ".png"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name
        text = extract_text_from_image(tmp_path)
        result = analyze_text(text)
        record_scan(
            scan_type="message",
            source="image",
            verdict=None,
            threat_level=result.threat_level,
            confidence=float(result.fraud_probability),
            payload={"filename": file.filename},
            result=result.model_dump(),
        )
        return result
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


@app.post("/api/message/analyze/image", response_model=MessageAnalyzeResponse)
async def api_message_image_analyze(file: UploadFile = File(...)):
    _validate_image_upload(file)
    contents = await _read_limited_upload(file, MAX_IMAGE_BYTES)
    try:
        from app.ocr.extract import extract_text_from_image
    except ModuleNotFoundError as exc:
        raise HTTPException(status_code=500, detail="OCR dependencies are not installed.") from exc

    suffix = Path(file.filename or "upload").suffix.lower() or ".png"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name
        text = extract_text_from_image(tmp_path)
        result = analyze_text(text)
        record_scan(
            scan_type="message",
            source="image",
            verdict=None,
            threat_level=result.threat_level,
            confidence=float(result.fraud_probability),
            payload={"filename": file.filename},
            result=result.model_dump(),
        )
        return result
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


@app.post("/predict/pdf", response_model=AnalysisResponse)
async def predict_pdf(file: UploadFile = File(...)):
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Unsupported PDF type.")
    contents = await _read_limited_upload(file, MAX_PDF_BYTES)
    try:
        from app.ocr.extract import extract_text_from_pdf
    except ModuleNotFoundError as exc:
        raise HTTPException(status_code=500, detail="OCR dependencies are not installed.") from exc

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name
        text = extract_text_from_pdf(tmp_path)
        result = analyze_text(text)
        record_scan(
            scan_type="message",
            source="pdf",
            verdict=None,
            threat_level=result.threat_level,
            confidence=float(result.fraud_probability),
            payload={"filename": file.filename},
            result=result.model_dump(),
        )
        return result
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


@app.post("/predict/currency/live")
async def predict_currency_live(file: UploadFile = File(...)):
    """Run the live note-tracking pipeline on a webcam frame."""
    _validate_image_upload(file)
    contents = await _read_limited_upload(file, MAX_IMAGE_BYTES)
    if _currency_inference_url:
        result_payload = await _relay_currency_upload("/predict/currency/live", file, contents)
        record_scan(scan_type="currency_live", source="webcam", verdict=result_payload.get("currency_status"), threat_level=None, confidence=result_payload.get("confidence_percentage"), payload={"frame_name": file.filename}, result=result_payload)
        return result_payload

    frame = _decode_image(contents)
    tracker = _get_currency_tracker()
    if tracker is None:
        raise HTTPException(status_code=503, detail="Currency model is not ready.")

    try:
        with _currency_lock:
            _, bbox, label, confidence, fake_prob, real_prob = tracker.process_frame(frame)
        confidence_pct = float(confidence * 100)
        is_fake = fake_prob > real_prob
        recommendation = (
            'DO NOT ACCEPT - Currency appears to be counterfeit'
            if is_fake
            else 'Currency appears authentic'
        ) if label != 'NO NOTE' else 'No currency note detected. Position the note clearly in the frame.'
        result_payload = {
            'status': 'success',
            'currency_status': label,
            'fake_probability': float(fake_prob),
            'real_probability': float(real_prob),
            'confidence_percentage': confidence_pct,
            'recommendation': recommendation,
            'details': {
                'confidence_level': (
                    'HIGH' if confidence_pct > 80
                    else 'MEDIUM' if confidence_pct > 60
                    else 'LOW'
                ),
                'tracking_status': 'TRACKING' if bbox is not None else 'NO NOTE',
                'bbox': list(bbox) if bbox is not None else None,
                'tracking_confidence': float(tracker.last_tracking_confidence),
            },
            'bbox': list(bbox) if bbox is not None else None,
        }
        record_scan(
            scan_type="currency_live",
            source="webcam",
            verdict=label,
            threat_level=None,
            confidence=confidence_pct,
            payload={"frame_name": file.filename},
            result=result_payload,
        )
        return result_payload
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Live currency analysis failed.") from exc


@app.post("/predict/currency", response_model=CurrencyDetectionResponse)
async def predict_currency(file: UploadFile = File(...)):
    """Detect if a currency note in an uploaded image is real or counterfeit."""
    _validate_image_upload(file)
    contents = await _read_limited_upload(file, MAX_IMAGE_BYTES)
    if _currency_inference_url:
        return await _relay_currency_upload("/predict/currency", file, contents)

    frame = _decode_image(contents)
    tracker = _get_currency_tracker()
    if tracker is None:
        raise HTTPException(status_code=503, detail="Currency model is not ready.")

    try:
        with _currency_lock:
            bbox, label, confidence, fake_prob, real_prob = tracker.process_isolated_frame(frame)
        confidence_pct = float(confidence * 100)
        is_fake = fake_prob > real_prob
        recommendation = (
            'DO NOT ACCEPT - Currency appears to be counterfeit'
            if is_fake
            else 'Currency appears authentic'
        ) if label != 'NO NOTE' else 'No currency note detected. Position the note clearly in the frame.'
        response = CurrencyDetectionResponse(
            status='success',
            currency_status=label,
            fake_probability=float(fake_prob),
            real_probability=float(real_prob),
            confidence_percentage=confidence_pct,
            recommendation=recommendation,
            details={
                'confidence_level': (
                    'HIGH' if confidence_pct > 80
                    else 'MEDIUM' if confidence_pct > 60
                    else 'LOW'
                ),
                'tracking_status': 'TRACKING' if bbox is not None else 'NO NOTE',
                'bbox': list(bbox) if bbox is not None else None,
            },
            bbox=list(bbox) if bbox is not None else None,
        )
        record_scan(
            scan_type="currency_upload",
            source="image",
            verdict=response.currency_status,
            threat_level=None,
            confidence=response.confidence_percentage,
            payload={"filename": file.filename},
            result=response.model_dump(),
        )
        return response
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Currency analysis failed.") from exc


@app.post("/api/currency/analyze", response_model=CurrencyAnalyzeResponse)
async def api_currency_analyze(file: UploadFile = File(...)):
    _validate_image_upload(file)
    contents = await _read_limited_upload(file, MAX_IMAGE_BYTES)
    if _currency_inference_url:
        relay_result = await _relay_currency_upload("/api/currency/analyze", file, contents)
        record_scan(scan_type='currency_upload', source='image', verdict=relay_result.get('verdict'), threat_level=None, confidence=relay_result.get('confidence'), payload={'filename': file.filename}, result=relay_result)
        return relay_result

    frame = _decode_image(contents)
    tracker = _get_currency_tracker()
    if tracker is None:
        raise HTTPException(status_code=503, detail="Currency model is not ready.")
    try:
        with _currency_lock:
            bbox, verdict, confidence, fake_prob, real_prob = tracker.process_isolated_frame(frame)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Currency analysis failed.") from exc
    inference = {
        'status': 'success',
        'currency_status': verdict,
        'fake_probability': fake_prob,
        'real_probability': real_prob,
        'confidence_percentage': confidence * 100,
        'recommendation': 'DO NOT ACCEPT - Currency appears to be counterfeit' if fake_prob > real_prob else 'Currency appears authentic',
    }

    if inference.get('status') != 'success':
        raise HTTPException(status_code=500, detail=inference.get('message', 'Currency analysis failed.'))

    verdict = inference['currency_status']
    auth_prob = float(inference['real_probability'])
    counter_prob = float(inference['fake_probability'])
    confidence = float(inference['confidence_percentage'])
    result_payload = {
        'verdict': verdict,
        'confidence': confidence,
        'authentic_probability': auth_prob * 100.0 if auth_prob <= 1 else auth_prob,
        'counterfeit_probability': counter_prob * 100.0 if counter_prob <= 1 else counter_prob,
        'recommendation': inference['recommendation'],
    }
    record_scan(
        scan_type='currency_upload',
        source='image',
        verdict=verdict,
        threat_level=None,
        confidence=confidence,
        payload={'filename': file.filename},
        result=result_payload,
    )
    return result_payload


@app.websocket("/api/currency/live")
async def websocket_currency_live(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_bytes()
            frame_array = np.frombuffer(data, dtype=np.uint8)
            frame = cv2.imdecode(frame_array, cv2.IMREAD_COLOR)
            if frame is None:
                await websocket.send_json({"error": "Could not decode frame."})
                continue
            try:
                if _currency_inference_url:
                    timeout = httpx.Timeout(float(os.getenv("CURRENCY_INFERENCE_TIMEOUT_SECONDS", "30")))
                    async with httpx.AsyncClient(timeout=timeout) as client:
                        try:
                            response = await client.post(
                                f"{_currency_inference_url}/api/currency/live",
                                files={"file": ("frame.jpg", data, "image/jpeg")},
                            )
                            response.raise_for_status()
                            relay = response.json()
                            await websocket.send_json(relay)
                            continue
                        except httpx.HTTPError:
                            await websocket.send_json({"error": "Currency inference service is temporarily unavailable."})
                            continue

                tracker = _get_currency_tracker()
                if tracker is None:
                    await websocket.send_json({"error": _currency_tracker_error or "Currency model is not ready."})
                    continue
                with _currency_lock:
                    _, bbox, label, confidence, fake_prob, real_prob = tracker.process_frame(frame)
                confidence_pct = float(confidence * 100)
                recommendation = (
                    'DO NOT ACCEPT - Currency appears to be counterfeit'
                    if fake_prob > real_prob
                    else 'Currency appears authentic'
                ) if label != 'NO NOTE' else 'No currency note detected. Position the note clearly in the frame.'
                response_payload = {
                    'verdict': label,
                    'confidence': confidence_pct,
                    'authentic_probability': float(real_prob) * 100.0,
                    'counterfeit_probability': float(fake_prob) * 100.0,
                    'recommendation': recommendation,
                }
                record_scan(
                    scan_type="currency_live",
                    source="websocket",
                    verdict=label,
                    threat_level=None,
                    confidence=confidence_pct,
                    payload={},
                    result=response_payload,
                )
                await websocket.send_json(response_payload)
            except Exception:
                await websocket.send_json({"error": "Currency frame analysis failed."})
    except WebSocketDisconnect:
        return


@app.get("/api/analytics")
def api_analytics(limit: int = 200, scan_type: str | None = None):
    return {"history": get_scan_history(limit=limit, scan_type=scan_type)}


@app.get("/api/alerts")
def api_alerts(limit: int = 10):
    return {"alerts": get_latest_alerts(limit)}


@app.get("/api/news")
def api_news(limit: int = 10):
    return {"news": get_latest_news(limit)}


@app.on_event("startup")
def on_startup():
    seed_alerts_and_news()

"""
AgriVision - API Routes
========================
All endpoint handlers for the FastAPI application.
"""
import asyncio
import io
import os
import sys
import time
from pathlib import Path as FilePath

from fastapi import APIRouter, File, HTTPException, Path, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from loguru import logger

sys.path.append(str(FilePath(__file__).parent.parent))
from api.schemas import (
    BatchRecommendationResponse,
    ChatRequest,
    ChatResponse,
    DetectionResponse,
    EnhancedDiagnosisRequest,
    EnhancedDiagnosisResponse,
    ErrorResponse,
    HealthCheckResponse,
    RecommendationRequest,
    RecommendationResponse,
    SoilQueryRequest,
    SoilResponse,
)
from utils.config import (
    API_VERSION,
    CONFIDENCE_THRESHOLD,
    DISEASE_CLASSES,
    IOU_THRESHOLD,
    MAX_UPLOAD_SIZE,
    MODELS_DIR,
    TRAINED_MODEL_PATH,
    TRAINED_ONNX_PATH,
)
from utils.helpers import format_detection_result

# ============================================
# ROUTER SETUP
# ============================================
router = APIRouter(prefix=f"/api/{API_VERSION}", tags=["AgriVision"])

# Lazy-loaded engines (initialized on first use)
_yolo_model = None
_geo_engine = None
_rec_engine = None


def _ultralytics_available() -> bool:
    try:
        import ultralytics  # noqa: F401 - heavy, but it is used right after when present
    except ImportError:
        return False
    return True


def get_yolo_model():
    """Lazy-load the disease model.

    With Ultralytics/PyTorch installed (local dev, Docker) the .pt weights are used.
    Without them (serverless hosts such as Vercel) the ONNX export runs on onnxruntime.
    Set AGRIVISION_BACKEND=onnx to force the ONNX path.
    """
    global _yolo_model
    if _yolo_model is None:
        force_onnx = os.getenv("AGRIVISION_BACKEND", "").lower() == "onnx"
        if (force_onnx or not _ultralytics_available()) and TRAINED_ONNX_PATH.exists():
            from api.onnx_detector import OnnxYolo
            _yolo_model = OnnxYolo(TRAINED_ONNX_PATH)
            logger.info(f"✅ Loaded ONNX model (onnxruntime): {TRAINED_ONNX_PATH}")
            return _yolo_model
        try:
            from ultralytics import YOLO
            # Try to load the best trained model, fallback to base model
            # Kaggle training output path
            best_paths = [
                MODELS_DIR / "runs" / "agri_field_master" / "weights" / "best.pt",
                MODELS_DIR / "runs" / "agri_vision_v1" / "weights" / "best.pt",
                MODELS_DIR / "best.pt",
                TRAINED_MODEL_PATH,
            ]
            loaded = False
            for best_path in best_paths:
                if best_path.exists():
                    _yolo_model = YOLO(str(best_path))
                    logger.info(f"✅ Loaded trained model: {best_path}")
                    loaded = True
                    break
            if not loaded:
                _yolo_model = YOLO("yolo11n.pt")
                logger.error(
                    "⚠️ No trained disease model found — using base YOLOv11n (COCO classes). "
                    "Disease results will be WRONG. Set AGRIVISION_MODEL_PATH to best.pt."
                )
        except Exception as e:
            logger.error(f"❌ Failed to load YOLO model: {e}")
            raise
    return _yolo_model


# Soil data only refines the advice. SoilGrids often takes 7-15 s (or errors), so a scan
# waits at most this long; the lookup keeps running in the background and is cached
# (per ~100 m) for the next scan from the same field.
SOIL_ADVICE_WAIT_SECONDS = 6


async def _soil_for_advice(lat: float, lon: float) -> dict | None:
    """Soil data for recommendations, or None if unavailable within SOIL_ADVICE_WAIT_SECONDS."""
    try:
        engine = get_geo_engine()
        # asyncio.to_thread (not run_in_threadpool) so the timeout can abandon the wait.
        return await asyncio.wait_for(asyncio.to_thread(engine.get_soil_data, lat, lon),
                                      timeout=SOIL_ADVICE_WAIT_SECONDS)
    except TimeoutError:
        logger.info(f"⏱️ Soil data for ({lat}, {lon}) not ready in {SOIL_ADVICE_WAIT_SECONDS}s; advising without it")
    except Exception:
        logger.warning("Could not fetch soil data for recommendation enrichment")
    return None


def get_geo_engine():
    """Lazy-load GeoEngine."""
    global _geo_engine
    if _geo_engine is None:
        # Add src directory to path and import the geo engine module
        src_dir = str(FilePath(__file__).parent.parent)
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from importlib import import_module
        geo_module = import_module('03_geo_engine')
        _geo_engine = geo_module.GeoEngine()
    return _geo_engine


def get_rec_engine():
    """Lazy-load RecommendationEngine."""
    global _rec_engine
    if _rec_engine is None:
        sys.path.append(str(FilePath(__file__).parent.parent))
        from importlib import import_module
        rec_module = import_module('04_recommendation')
        _rec_engine = rec_module.RecommendationEngine()
    return _rec_engine


# ============================================
# DETECTION ENDPOINTS
# ============================================
@router.post("/detect", response_model=DetectionResponse, responses={400: {"model": ErrorResponse}})
async def detect_disease(
    image: UploadFile = File(..., description="Plant image to analyze"),
    confidence: float = Query(default=CONFIDENCE_THRESHOLD, ge=0.1, le=1.0),
):
    """
    🔬 Detect plant diseases from an uploaded image.
    
    Upload a photo of a plant leaf and get instant disease detection results.
    Returns bounding boxes, disease names, and confidence scores.
    """
    start_time = time.time()
    (img_width, img_height), raw = await _run_detection(image, confidence)
    detections = [format_detection_result(d['class_name'], d['confidence'], d['bbox']) for d in raw]
    processing_time = (time.time() - start_time) * 1000

    return DetectionResponse(
        success=True,
        image_size={"width": img_width, "height": img_height},
        detections=detections,
        count=len(detections),
        processing_time_ms=round(processing_time, 1)
    )


async def _run_detection(image: UploadFile, confidence: float) -> tuple[tuple[int, int], list[dict]]:
    """Validate an uploaded image, run the model once, and return its raw detections.

    Returns ((width, height), [{'class_name', 'confidence', 'bbox'}, ...]).
    Raises HTTPException 400 for bad input and 500 if inference fails.
    """
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (JPEG, PNG, etc.)")

    await image.seek(0)
    contents = await image.read()
    if len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(status_code=400, detail=f"Image too large. Max size: {MAX_UPLOAD_SIZE // (1024*1024)}MB")

    try:
        from PIL import Image, ImageOps
        img = Image.open(io.BytesIO(contents))
        # Phone cameras store portrait shots sideways plus an EXIF rotation tag;
        # apply it so the model sees the leaf the way the farmer took it.
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not process image. Ensure it's a valid image file.")

    try:
        model = get_yolo_model()
        # Inference is CPU-bound: run it off the event loop so other requests stay responsive.
        results = await run_in_threadpool(model, img, conf=confidence, iou=IOU_THRESHOLD)
    except Exception as e:
        logger.error(f"Detection error: {e}")
        raise HTTPException(status_code=500, detail="Model inference failed")

    detections = []
    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            cls_name = DISEASE_CLASSES[cls_id] if cls_id < len(DISEASE_CLASSES) else f"unknown_class_{cls_id}"
            detections.append({
                'class_name': cls_name,
                'confidence': float(box.conf[0]),
                'bbox': box.xyxy[0].tolist(),
            })
    return img.size, detections


# ============================================
# SOIL ENDPOINTS
# ============================================
@router.get("/soil/{lat}/{lon}", response_model=SoilResponse)
async def get_soil_data(
    lat: float = Path(..., ge=-90, le=90, description="Latitude"),
    lon: float = Path(..., ge=-180, le=180, description="Longitude"),
):
    """
    🌍 Get soil data for any location on Earth.
    
    Returns soil properties (pH, clay, sand, organic carbon),
    soil texture classification, health score, and crop recommendations.
    Data sourced from ISRIC SoilGrids 2.0.
    """
    try:
        engine = get_geo_engine()
        data = await run_in_threadpool(engine.get_soil_data, lat, lon)

        # Sanitize for Pydantic: ensure health_score is None or has all fields
        classification = data.get('classification', {})
        hs = classification.get('health_score')
        if isinstance(hs, dict) and not hs:
            # Empty dict → None so Optional[SoilHealthScore] validates
            classification['health_score'] = None

        # Ensure 'depth' is present (required by SoilResponse)
        data.setdefault('depth', '0-5cm')

        return data
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Soil data error: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch soil data")


@router.post("/soil", response_model=SoilResponse)
async def query_soil_data(request: SoilQueryRequest):
    """🌍 Get soil data (POST variant for complex queries)."""
    return await get_soil_data(request.latitude, request.longitude)


# ============================================
# RECOMMENDATION ENDPOINTS
# ============================================
@router.post("/recommend", response_model=RecommendationResponse)
async def get_recommendation(request: RecommendationRequest):
    """
    💊 Get treatment recommendation for a detected disease.
    
    Optionally provide coordinates for soil-aware recommendations.
    """
    try:
        rec_engine = get_rec_engine()
        
        # Get soil data if coordinates provided
        soil_data = None
        if request.latitude is not None and request.longitude is not None:
            soil_data = await _soil_for_advice(request.latitude, request.longitude)
        
        recommendation = rec_engine.get_recommendation(
            request.disease_name,
            request.confidence,
            soil_data
        )
        
        return RecommendationResponse(
            success=True,
            recommendation=recommendation
        )
    except Exception as e:
        logger.error(f"Recommendation error: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate recommendation")


@router.post("/detect-and-recommend", response_model=BatchRecommendationResponse)
async def detect_and_recommend(
    image: UploadFile = File(...),
    latitude: float | None = Query(None, ge=-90, le=90),
    longitude: float | None = Query(None, ge=-180, le=180),
    confidence: float = Query(default=CONFIDENCE_THRESHOLD, ge=0.1, le=1.0),
):
    """
    🔬💊 Full pipeline: Detect diseases AND get treatment recommendations.
    
    Upload an image and optionally provide GPS coordinates for soil-aware advice.
    """
    # Single inference pass; the raw class names drive the treatment lookup.
    _, raw = await _run_detection(image, confidence)
    detections = [{'class_name': d['class_name'], 'confidence': d['confidence']} for d in raw]

    # Get soil data if coordinates provided
    soil_data = None
    if latitude is not None and longitude is not None:
        soil_data = await _soil_for_advice(latitude, longitude)
    
    # Get batch recommendations
    rec_engine = get_rec_engine()
    report = rec_engine.get_batch_recommendations(detections, soil_data)
    
    return BatchRecommendationResponse(
        success=True,
        **report
    )


# ============================================
# UTILITY ENDPOINTS
# ============================================
@router.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """❤️ Check system health and service status."""
    model_loaded = _yolo_model is not None
    from api.llm_service import llm_status
    ai_helper = await run_in_threadpool(llm_status)

    return HealthCheckResponse(
        status="healthy",
        version="2.0.0",
        model_loaded=model_loaded,
        services={
            "vision_engine": "ready" if model_loaded else "not_loaded",
            "geo_engine": "ready" if _geo_engine is not None else "not_loaded",
            "recommendation_engine": "ready" if _rec_engine is not None else "not_loaded",
            # 'openrouter', 'ollama' or 'not_configured' — the web app hides AI features when not configured
            "ai_helper": ai_helper,
        }
    )


@router.get("/classes")
async def list_classes():
    """📋 List all supported disease classes."""
    return {
        "count": len(DISEASE_CLASSES),
        "classes": {i: name for i, name in enumerate(DISEASE_CLASSES)}
    }


@router.get("/metrics")
async def get_metrics():
    """📊 Get API usage metrics."""
    from api.middleware import metrics
    return {
        "success": True,
        **metrics.get_summary(),
    }


# ============================================
# LLM-ENHANCED ENDPOINTS
# ============================================
@router.post("/chat", response_model=ChatResponse)
async def farmer_chat(request: ChatRequest):
    """
    💬 Chat with AgriVision AI assistant.

    Ask any farming question — diseases, fertilizers, soil, crops, weather tips.
    Supports multilingual: en, ur, hi, pt, es, ar, fr, zh.
    """
    try:
        from api.llm_service import chat_with_farmer
        history = [{"role": m.role, "text": m.text} for m in request.history]
        reply = await chat_with_farmer(request.message, history, request.language)
        return ChatResponse(success=True, reply=reply, language=request.language)
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail="AI chat temporarily unavailable")


@router.post("/enhanced-diagnosis", response_model=EnhancedDiagnosisResponse)
async def enhanced_diagnosis(request: EnhancedDiagnosisRequest):
    """
    🤖 Get a farmer-friendly AI explanation of detection results.

    Takes raw YOLO detections + optional soil data and returns a warm,
    actionable explanation in the farmer's language.
    """
    try:
        from api.llm_service import get_enhanced_diagnosis
        explanation = await get_enhanced_diagnosis(
            request.detections, request.soil_data, request.language
        )
        if not explanation:
            raise ValueError("Empty response from LLM")
        return EnhancedDiagnosisResponse(
            success=True, explanation=explanation, language=request.language
        )
    except Exception as e:
        logger.error(f"Enhanced diagnosis error: {e}")
        raise HTTPException(status_code=500, detail="AI explanation temporarily unavailable")

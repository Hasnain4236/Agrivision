"""
AgriVision - API Routes
========================
All endpoint handlers for the FastAPI application.
"""
import io
import time
import sys
from pathlib import Path as FilePath
from typing import Optional
from fastapi import APIRouter, UploadFile, File, HTTPException, Query, Path
from loguru import logger

sys.path.append(str(FilePath(__file__).parent.parent))
from api.schemas import (
    DetectionResponse, SoilResponse, SoilQueryRequest,
    RecommendationRequest, RecommendationResponse,
    BatchRecommendationResponse, HealthCheckResponse, ErrorResponse,
    ChatRequest, ChatResponse, EnhancedDiagnosisRequest, EnhancedDiagnosisResponse,
)
from utils.config import (
    MODELS_DIR, CONFIDENCE_THRESHOLD, IOU_THRESHOLD,
    DISEASE_CLASSES, MAX_UPLOAD_SIZE, API_VERSION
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


def get_yolo_model():
    """Lazy-load YOLO model."""
    global _yolo_model
    if _yolo_model is None:
        try:
            from ultralytics import YOLO
            # Try to load the best trained model, fallback to base model
            # Kaggle training output path
            best_paths = [
                MODELS_DIR / "runs" / "agri_field_master" / "weights" / "best.pt",
                MODELS_DIR / "runs" / "agri_vision_v1" / "weights" / "best.pt",
                MODELS_DIR / "best.pt",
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
                logger.warning("⚠️ Using base YOLOv11n model (not trained on agricultural data)")
        except Exception as e:
            logger.error(f"❌ Failed to load YOLO model: {e}")
            raise
    return _yolo_model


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
    
    # Validate file type
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (JPEG, PNG, etc.)")
    
    # Read image
    contents = await image.read()
    if len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(status_code=400, detail=f"Image too large. Max size: {MAX_UPLOAD_SIZE // (1024*1024)}MB")
    
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(contents))
        img_width, img_height = img.size
    except Exception:
        raise HTTPException(status_code=400, detail="Could not process image. Ensure it's a valid image file.")
    
    # Run detection
    try:
        model = get_yolo_model()
        results = model(img, conf=confidence, iou=IOU_THRESHOLD)
    except Exception as e:
        logger.error(f"Detection error: {e}")
        raise HTTPException(status_code=500, detail="Model inference failed")
    
    # Parse results
    detections = []
    for result in results:
        boxes = result.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            
            cls_name = DISEASE_CLASSES[cls_id] if cls_id < len(DISEASE_CLASSES) else f"unknown_class_{cls_id}"
            det = format_detection_result(cls_name, conf, xyxy)
            detections.append(det)
    
    processing_time = (time.time() - start_time) * 1000
    
    return DetectionResponse(
        success=True,
        image_size={"width": img_width, "height": img_height},
        detections=detections,
        count=len(detections),
        processing_time_ms=round(processing_time, 1)
    )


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
        data = engine.get_soil_data(lat, lon)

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
            try:
                geo_engine = get_geo_engine()
                soil_data = geo_engine.get_soil_data(request.latitude, request.longitude)
            except Exception:
                logger.warning("Could not fetch soil data for recommendation enrichment")
        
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
    latitude: Optional[float] = Query(None, ge=-90, le=90),
    longitude: Optional[float] = Query(None, ge=-180, le=180),
    confidence: float = Query(default=CONFIDENCE_THRESHOLD, ge=0.1, le=1.0),
):
    """
    🔬💊 Full pipeline: Detect diseases AND get treatment recommendations.
    
    Upload an image and optionally provide GPS coordinates for soil-aware advice.
    """
    # First, run detection — reset file position since detect_disease reads it
    await image.seek(0)
    det_response = await detect_disease(image, confidence)
    
    # Re-run model to get raw class IDs for treatment lookup
    # (detection response has parsed crop/condition but we need original class names)
    await image.seek(0)
    contents = await image.read()
    from PIL import Image as PILImage
    img = PILImage.open(io.BytesIO(contents))
    model = get_yolo_model()
    raw_results = model(img, conf=confidence, iou=IOU_THRESHOLD)
    
    # Build detections with original class names
    detections = []
    for result in raw_results:
        boxes = result.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            cls_name = DISEASE_CLASSES[cls_id] if cls_id < len(DISEASE_CLASSES) else f"unknown_class_{cls_id}"
            detections.append({
                'class_name': cls_name,
                'confidence': conf,
            })
    
    # Get soil data if coordinates provided
    soil_data = None
    if latitude is not None and longitude is not None:
        try:
            geo_engine = get_geo_engine()
            soil_data = geo_engine.get_soil_data(latitude, longitude)
        except Exception:
            pass
    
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
    
    return HealthCheckResponse(
        status="healthy",
        version="2.0.0",
        model_loaded=model_loaded,
        services={
            "vision_engine": "ready" if model_loaded else "not_loaded",
            "geo_engine": "ready" if _geo_engine is not None else "not_loaded",
            "recommendation_engine": "ready" if _rec_engine is not None else "not_loaded",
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

"""
AgriVision - Pydantic Schemas
==============================
Request/Response models for the API.
"""
from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


# ============================================
# ENUMS
# ============================================
class SeverityLevel(str, Enum):
    critical = "critical"
    high = "high"
    medium = "medium"
    low = "low"
    none = "none"
    unknown = "unknown"


# ============================================
# DETECTION SCHEMAS
# ============================================
class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    crop: str
    condition: str
    is_healthy: bool
    confidence: float = Field(..., ge=0, le=100, description="Confidence percentage")
    bounding_box: BoundingBox


class DetectionResponse(BaseModel):
    success: bool = True
    image_size: dict
    detections: list[Detection]
    count: int
    processing_time_ms: float


# ============================================
# SOIL SCHEMAS
# ============================================
class SoilProperty(BaseModel):
    value: float
    unit: str


class SoilHealthScore(BaseModel):
    overall_score: float
    ph_score: float
    organic_carbon_score: float
    texture_score: float
    rating: str


class SoilClassification(BaseModel):
    texture: str
    health_score: Optional[SoilHealthScore] = None


class FertilizerAdvice(BaseModel):
    issue: str
    action: str
    priority: str


class SoilRecommendations(BaseModel):
    suitable_crops: list[str]
    fertilizer_advice: list[FertilizerAdvice]


class SoilResponse(BaseModel):
    success: bool = True
    location: dict
    properties: dict[str, SoilProperty]
    classification: SoilClassification
    recommendations: SoilRecommendations
    source: str
    depth: str


class SoilQueryRequest(BaseModel):
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)


# ============================================
# RECOMMENDATION SCHEMAS
# ============================================
class Recommendation(BaseModel):
    crop: str
    disease: str
    confidence: float
    severity: str
    immediate_action: str
    prevention: str
    fertilizer: str
    soil_specific_advice: Optional[str] = None
    urgency: str


class RecommendationRequest(BaseModel):
    disease_name: str
    confidence: float = Field(..., ge=0, le=1)
    latitude: Optional[float] = Field(None, ge=-90, le=90)
    longitude: Optional[float] = Field(None, ge=-180, le=180)


class RecommendationResponse(BaseModel):
    success: bool = True
    recommendation: Recommendation


class BatchRecommendationResponse(BaseModel):
    success: bool = True
    total_detections: int
    diseases_found: int
    healthy_found: int
    overall_status: str
    recommendations: list[Recommendation]
    general_advice: list[str]


# ============================================
# GENERAL SCHEMAS
# ============================================
class HealthCheckResponse(BaseModel):
    status: str = "healthy"
    version: str
    model_loaded: bool
    services: dict


class ErrorResponse(BaseModel):
    success: bool = False
    error: str
    detail: Optional[str] = None


# ============================================
# LLM / CHAT SCHEMAS
# ============================================
class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    text: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatMessage] = []
    language: str = "en"


class ChatResponse(BaseModel):
    success: bool = True
    reply: str
    language: str


class EnhancedDiagnosisRequest(BaseModel):
    detections: list[dict]
    soil_data: Optional[dict] = None
    language: str = "en"


class EnhancedDiagnosisResponse(BaseModel):
    success: bool = True
    explanation: str
    language: str

"""
AgriVision - Utility Helpers
Common functions used across the project.
"""
import os
import time
from pathlib import Path

from loguru import logger

# Log to files too, except on serverless hosts: their project dir is read-only (creating
# logs/ crashed the app at import) and their stderr already goes to the platform's logs.
if not (os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME")):
    try:
        logger.add(
            "logs/agrivision_{time}.log",
            rotation="10 MB",
            retention="30 days",
            level="INFO",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {module}:{function}:{line} | {message}"
        )
    except OSError as e:
        logger.warning(f"File logging disabled: {e}")


def timer(func):
    """Decorator to time function execution."""
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        logger.info(f"⏱️ {func.__name__} completed in {elapsed:.2f}s")
        return result
    return wrapper


def ensure_dir(path: str | Path) -> Path:
    """Create directory if it doesn't exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_image_files(directory: str | Path, extensions: tuple = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')) -> list:
    """Get all image files in a directory recursively."""
    directory = Path(directory)
    files = []
    for ext in extensions:
        files.extend(directory.rglob(f"*{ext}"))
    return sorted(files)


def calculate_iou(box1, box2):
    """Calculate Intersection over Union for two bounding boxes.
    Boxes are in format [x1, y1, x2, y2].
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def classify_soil_texture(clay: float, sand: float, silt: float) -> str:
    """Classify soil texture based on USDA soil texture triangle.
    
    Args:
        clay: Clay percentage (0-100)
        sand: Sand percentage (0-100)  
        silt: Silt percentage (0-100)
    
    Returns:
        Soil texture classification string
    """
    if clay >= 40:
        if silt >= 40:
            return "Silty Clay"
        elif sand >= 45:
            return "Sandy Clay"
        else:
            return "Clay"
    elif clay >= 27:
        if sand >= 20 and sand <= 45:
            return "Clay Loam"
        elif sand < 20:
            return "Silty Clay Loam"
        else:
            return "Sandy Clay Loam"
    elif clay >= 7 and clay < 27:
        if silt >= 50 and silt < 80:
            return "Silt Loam"
        elif silt >= 80:
            return "Silt"
        elif sand >= 52:
            return "Sandy Loam"
        else:
            return "Loam"
    else:
        if sand >= 85:
            return "Sand"
        elif sand >= 70:
            return "Loamy Sand"
        else:
            return "Sandy Loam"


def get_soil_health_score(ph: float, soc: float, clay: float, sand: float) -> dict:
    """Calculate a soil health score (0-100) based on key properties.
    
    Args:
        ph: Soil pH value
        soc: Soil organic carbon (g/kg)
        clay: Clay content (%)
        sand: Sand content (%)
    
    Returns:
        Dictionary with overall score and component scores
    """
    # pH score (optimal 6.0-7.5)
    if 6.0 <= ph <= 7.5:
        ph_score = 100
    elif 5.5 <= ph < 6.0 or 7.5 < ph <= 8.0:
        ph_score = 75
    elif 5.0 <= ph < 5.5 or 8.0 < ph <= 8.5:
        ph_score = 50
    else:
        ph_score = 25

    # Organic carbon score (higher is better, optimal > 20 g/kg)
    soc_score = min(100, (soc / 20) * 100)

    # Texture balance score (loamy is best)
    silt = 100 - clay - sand
    texture_score = 100 - abs(33 - clay) - abs(33 - sand) - abs(33 - silt)
    texture_score = max(0, min(100, texture_score))

    overall = (ph_score * 0.35 + soc_score * 0.40 + texture_score * 0.25)

    return {
        'overall_score': round(overall, 1),
        'ph_score': ph_score,
        'organic_carbon_score': round(soc_score, 1),
        'texture_score': round(texture_score, 1),
        'rating': 'Excellent' if overall >= 80 else 'Good' if overall >= 60 else 'Fair' if overall >= 40 else 'Poor'
    }


def format_detection_result(class_name: str, confidence: float, bbox: list) -> dict:
    """Format a single detection result for API response.
    
    Handles both formats:
      - New 38-class: 'Crop___Disease' (e.g., 'Tomato___Early_blight')
      - Legacy 24-class: 'crop_disease' (e.g., 'tomato_early_blight')
    """
    is_healthy = 'healthy' in class_name.lower()

    if '___' in class_name:
        # New PlantVillage 38-class format
        parts = class_name.split('___', 1)
        crop = parts[0].replace(',_', ', ').replace('_', ' ').title()
        disease_raw = parts[1] if len(parts) > 1 else 'Unknown'
        disease = 'Healthy' if is_healthy else disease_raw.replace('_', ' ').title()
    else:
        # Legacy format
        parts = class_name.split('_')
        crop = parts[0].title()
        disease = 'Healthy' if is_healthy else ' '.join(parts[1:]).title()

    return {
        'crop': crop,
        'condition': disease,
        'is_healthy': is_healthy,
        'confidence': round(confidence * 100, 1),
        'bounding_box': {
            'x1': round(bbox[0], 2),
            'y1': round(bbox[1], 2),
            'x2': round(bbox[2], 2),
            'y2': round(bbox[3], 2),
        }
    }

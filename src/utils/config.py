"""
AgriVision - Global Configuration
All project-wide settings and constants.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ============================================
# PATH CONFIGURATION
# ============================================
PROJECT_ROOT = Path(__file__).parent.parent.parent
# Serverless hosts (Vercel sets VERCEL=1) have a read-only project dir: only /tmp is writable.
IS_SERVERLESS = bool(os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"))
DATA_DIR = Path(
    os.getenv("AGRIVISION_DATA_DIR")
    or ("/tmp/agrivision-data" if IS_SERVERLESS else str(PROJECT_ROOT / "data"))
)
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SOIL_CACHE_DIR = DATA_DIR / "soil_cache"
MODELS_DIR = PROJECT_ROOT / "models"

# ============================================
# MODEL CONFIGURATION
# ============================================
YOLO_BASE_MODEL = "yolo11n.pt"
PRODUCTION_MODEL = MODELS_DIR / "production_v1.tflite"
# Trained 38-class disease model committed to the repo (models/ is gitignored,
# so a fresh clone only has this copy). Override with AGRIVISION_MODEL_PATH.
TRAINED_MODEL_PATH = Path(
    os.getenv("AGRIVISION_MODEL_PATH", str(PROJECT_ROOT / "Yolo_model" / "best.pt"))
)
# Same model exported to ONNX: used when PyTorch/Ultralytics aren't installed (e.g. Vercel).
TRAINED_ONNX_PATH = Path(
    os.getenv("AGRIVISION_ONNX_PATH", str(PROJECT_ROOT / "Yolo_model" / "best.onnx"))
)
IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

# ============================================
# DISEASE CLASSES (38 — matches PlantVillage Object Detection training)
# ============================================
DISEASE_CLASSES = [
    'Apple___Apple_scab',
    'Apple___Black_rot',
    'Apple___Cedar_apple_rust',
    'Apple___healthy',
    'Blueberry___healthy',
    'Cherry___Powdery_mildew',
    'Cherry___healthy',
    'Corn___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn___Common_rust',
    'Corn___Northern_Leaf_Blight',
    'Corn___healthy',
    'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)',
    'Peach___Bacterial_spot',
    'Peach___healthy',
    'Pepper,_bell___Bacterial_spot',
    'Pepper,_bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Raspberry___healthy',
    'Soybean___healthy',
    'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch',
    'Strawberry___healthy',
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy',
]

# Helper: map class name → human-readable (crop, disease) tuple
def parse_class_name(class_name: str) -> tuple[str, str]:
    """Parse 'Crop___Disease' into ('Crop', 'Disease') with formatting."""
    if '___' in class_name:
        parts = class_name.split('___', 1)
        crop = parts[0].replace(',_', ', ').replace('_', ' ').title()
        disease_raw = parts[1]
        if disease_raw.lower() == 'healthy':
            return crop, 'Healthy'
        disease = disease_raw.replace('_', ' ').title()
        return crop, disease
    # Fallback for legacy format
    parts = class_name.split('_')
    crop = parts[0].title()
    disease = ' '.join(parts[1:]).title() if len(parts) > 1 else 'Unknown'
    return crop, disease

# ============================================
# SOIL PROPERTIES (SoilGrids 2.0)
# ============================================
SOIL_PROPERTIES = {
    'clay': {
        'layer': 'clay_0-5cm_mean',
        'unit': 'g/kg',
        'description': 'Clay content (0-5cm depth)',
    },
    'sand': {
        'layer': 'sand_0-5cm_mean',
        'unit': 'g/kg',
        'description': 'Sand content (0-5cm depth)',
    },
    'silt': {
        'layer': 'silt_0-5cm_mean',
        'unit': 'g/kg',
        'description': 'Silt content (0-5cm depth)',
    },
    'ph': {
        'layer': 'phh2o_0-5cm_mean',
        'unit': 'pH * 10',
        'description': 'Soil pH in water (0-5cm depth)',
    },
    'soc': {
        'layer': 'soc_0-5cm_mean',
        'unit': 'dg/kg',
        'description': 'Soil organic carbon (0-5cm depth)',
    },
    'nitrogen': {
        'layer': 'nitrogen_0-5cm_mean',
        'unit': 'cg/kg',
        'description': 'Total nitrogen (0-5cm depth)',
    },
    'bdod': {
        'layer': 'bdod_0-5cm_mean',
        'unit': 'cg/cm³',
        'description': 'Bulk density (0-5cm depth)',
    },
}

SOILGRIDS_BASE_URL = "https://rest.isric.org/soilgrids/v2.0"
SOILGRIDS_WCS_URL = "https://maps.isric.org/mapserv"

# ============================================
# TRAINING HYPERPARAMETERS
# ============================================
TRAINING_CONFIG = {
    'epochs': 50,
    'batch_size': 16,
    'image_size': IMAGE_SIZE,
    'learning_rate': 0.01,
    'mosaic': 1.0,
    'hsv_h': 0.015,
    'hsv_s': 0.7,
    'hsv_v': 0.4,
    'fliplr': 0.5,
    'translate': 0.1,
    'scale': 0.5,
}

# ============================================
# API CONFIGURATION
# ============================================
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_VERSION = "v1"
API_TITLE = "AgriVision API"
API_DESCRIPTION = "AI-Powered Agricultural Intelligence System"
MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10MB

# ============================================
# TREATMENT DATABASE (keyed by 38-class names)
# ============================================
TREATMENT_DB = {
    # ── Apple ──
    'Apple___Apple_scab': {
        'severity': 'medium',
        'treatment': 'Apply fungicide (Captan or Myclobutanil) every 7-10 days during wet periods. Remove fallen leaves.',
        'prevention': 'Use scab-resistant varieties. Rake and destroy fallen leaves. Prune for air circulation.',
        'fertilizer': 'Balanced NPK (10-10-10). Avoid excess nitrogen which promotes new susceptible growth.',
    },
    'Apple___Black_rot': {
        'severity': 'high',
        'treatment': 'Apply Captan or Thiophanate-methyl fungicide. Remove mummified fruits and cankers.',
        'prevention': 'Prune dead wood. Remove mummy fruits. Maintain good tree hygiene.',
        'fertilizer': 'Calcium supplements strengthen cell walls. Apply potash fertilizer.',
    },
    'Apple___Cedar_apple_rust': {
        'severity': 'medium',
        'treatment': 'Apply Myclobutanil or Mancozeb at pink bud stage and petal fall.',
        'prevention': 'Remove nearby juniper/cedar trees (alternate host). Use resistant varieties.',
        'fertilizer': 'Balanced NPK. Ensure adequate potassium for disease resistance.',
    },
    # ── Cherry ──
    'Cherry___Powdery_mildew': {
        'severity': 'medium',
        'treatment': 'Apply sulfur-based or potassium bicarbonate fungicide. Remove heavily infected shoots.',
        'prevention': 'Ensure good air circulation. Avoid overhead irrigation. Use resistant varieties.',
        'fertilizer': 'Avoid excess nitrogen. Apply balanced NPK with extra potassium.',
    },
    # ── Corn ──
    'Corn___Cercospora_leaf_spot Gray_leaf_spot': {
        'severity': 'high',
        'treatment': 'Apply strobilurin or triazole fungicide (Azoxystrobin, Propiconazole). Remove crop debris.',
        'prevention': 'Rotate crops (avoid corn-after-corn). Use resistant hybrids. Tillage to bury residue.',
        'fertilizer': 'Balanced NPK (10-10-10) to strengthen plant immunity.',
    },
    'Corn___Common_rust': {
        'severity': 'medium',
        'treatment': 'Apply triazole-based fungicide (Propiconazole). Monitor closely for spread.',
        'prevention': 'Plant resistant hybrids. Avoid late planting. Scout fields regularly.',
        'fertilizer': 'Potassium-rich fertilizer to strengthen cell walls.',
    },
    'Corn___Northern_Leaf_Blight': {
        'severity': 'high',
        'treatment': 'Apply fungicide (Azoxystrobin or Pyraclostrobin). Remove infected leaves.',
        'prevention': 'Rotate crops. Use resistant varieties. Ensure proper plant spacing.',
        'fertilizer': 'Balanced NPK (10-10-10). Adequate nitrogen for vigorous growth.',
    },
    # ── Grape ──
    'Grape___Black_rot': {
        'severity': 'high',
        'treatment': 'Apply Mancozeb or Myclobutanil fungicide before and after bloom. Remove mummified berries.',
        'prevention': 'Remove mummy berries and infected canes. Good canopy management for air flow.',
        'fertilizer': 'Avoid excess nitrogen. Apply potassium and calcium for berry strength.',
    },
    'Grape___Esca_(Black_Measles)': {
        'severity': 'critical',
        'treatment': 'No chemical cure available. Remove severely infected vines. Apply wound protectants after pruning.',
        'prevention': 'Minimize pruning wounds. Apply wound sealant. Avoid stress on vines.',
        'fertilizer': 'Balanced fertilization. Avoid water stress. Maintain vine vigor.',
    },
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': {
        'severity': 'medium',
        'treatment': 'Apply Mancozeb or copper-based fungicide. Remove infected leaves.',
        'prevention': 'Good canopy management. Remove leaf litter. Ensure proper spacing.',
        'fertilizer': 'Balanced NPK. Potassium-rich fertilizer for disease resistance.',
    },
    # ── Orange ──
    'Orange___Haunglongbing_(Citrus_greening)': {
        'severity': 'critical',
        'treatment': 'No cure exists. Control Asian citrus psyllid vector with insecticides (Imidacloprid). Remove infected trees.',
        'prevention': 'Use certified disease-free nursery stock. Control psyllid populations. Quarantine new plants.',
        'fertilizer': 'Enhanced nutrition program: frequent micro-nutrient foliar sprays (Zn, Mn, Fe, B).',
    },
    # ── Peach ──
    'Peach___Bacterial_spot': {
        'severity': 'high',
        'treatment': 'Apply copper-based bactericide (Bordeaux mixture) or oxytetracycline. Remove infected shoots.',
        'prevention': 'Use resistant varieties. Avoid overhead irrigation. Ensure good air circulation.',
        'fertilizer': 'Avoid excess nitrogen. Apply calcium to strengthen tissue.',
    },
    # ── Pepper, Bell ──
    'Pepper,_bell___Bacterial_spot': {
        'severity': 'high',
        'treatment': 'Apply copper hydroxide + Mancozeb. Remove severely infected plants.',
        'prevention': 'Use disease-free seeds. Rotate with non-solanaceous crops. Avoid overhead watering.',
        'fertilizer': 'Balanced NPK. Calcium supplements to strengthen cell walls.',
    },
    # ── Potato ──
    'Potato___Early_blight': {
        'severity': 'medium',
        'treatment': 'Apply Chlorothalonil or Mancozeb fungicide every 7-10 days.',
        'prevention': 'Use certified seed. Maintain adequate nutrition. Mulch soil to reduce splash.',
        'fertilizer': 'Calcium and magnesium supplements. NPK 15-15-15.',
    },
    'Potato___Late_blight': {
        'severity': 'critical',
        'treatment': 'Apply Metalaxyl + Mancozeb immediately. Remove and destroy infected plants.',
        'prevention': 'Use resistant varieties. Avoid overhead irrigation. Ensure good drainage.',
        'fertilizer': 'Phosphorus-rich fertilizer for root strength. Avoid excess nitrogen.',
    },
    # ── Squash ──
    'Squash___Powdery_mildew': {
        'severity': 'medium',
        'treatment': 'Apply sulfur or potassium bicarbonate fungicide. Neem oil also effective.',
        'prevention': 'Ensure good air circulation. Avoid wetting leaves. Use resistant varieties.',
        'fertilizer': 'Balanced NPK. Avoid excess nitrogen which promotes susceptible new growth.',
    },
    # ── Strawberry ──
    'Strawberry___Leaf_scorch': {
        'severity': 'medium',
        'treatment': 'Apply copper-based fungicide. Remove and destroy infected leaves.',
        'prevention': 'Ensure good drainage. Avoid overhead irrigation. Rotate planting beds.',
        'fertilizer': 'Balanced fertilizer. Avoid excess nitrogen. Apply potassium for disease resistance.',
    },
    # ── Tomato ──
    'Tomato___Bacterial_spot': {
        'severity': 'high',
        'treatment': 'Apply copper-based bactericide. Remove infected leaves and fruit.',
        'prevention': 'Use disease-free seeds. Avoid overhead watering. Rotate crops 2-3 years.',
        'fertilizer': 'Calcium nitrate to prevent blossom end rot and strengthen tissue.',
    },
    'Tomato___Early_blight': {
        'severity': 'medium',
        'treatment': 'Apply Chlorothalonil or copper fungicide. Remove lower leaves.',
        'prevention': 'Stake plants for air circulation. Mulch around base. Rotate crops.',
        'fertilizer': 'Balanced NPK with extra potassium.',
    },
    'Tomato___Late_blight': {
        'severity': 'critical',
        'treatment': 'Apply Metalaxyl + Mancozeb or Chlorothalonil immediately. Remove infected plants.',
        'prevention': 'Use resistant varieties. Avoid overhead irrigation. Ensure air circulation.',
        'fertilizer': 'Phosphorus-rich fertilizer. Avoid excess nitrogen.',
    },
    'Tomato___Leaf_Mold': {
        'severity': 'medium',
        'treatment': 'Apply Chlorothalonil or copper fungicide. Improve ventilation in greenhouses.',
        'prevention': 'Increase air circulation. Reduce humidity. Avoid overhead irrigation.',
        'fertilizer': 'Balanced NPK. Calcium supplements help strengthen leaf tissue.',
    },
    'Tomato___Septoria_leaf_spot': {
        'severity': 'medium',
        'treatment': 'Apply Chlorothalonil or Mancozeb fungicide. Remove infected lower leaves.',
        'prevention': 'Mulch to prevent splash. Stake plants. Rotate crops. Avoid wet foliage.',
        'fertilizer': 'Balanced NPK (10-10-10). Adequate potassium for resistance.',
    },
    'Tomato___Spider_mites Two-spotted_spider_mite': {
        'severity': 'high',
        'treatment': 'Apply miticide (Abamectin) or insecticidal soap. Spray undersides of leaves. Introduce predatory mites.',
        'prevention': 'Keep plants well-watered (mites thrive in dry conditions). Avoid dusty conditions.',
        'fertilizer': 'Balanced fertilization. Adequate watering is more important than fertilizer.',
    },
    'Tomato___Target_Spot': {
        'severity': 'medium',
        'treatment': 'Apply Chlorothalonil or Azoxystrobin fungicide. Remove infected leaves.',
        'prevention': 'Ensure good air circulation. Avoid overhead irrigation. Rotate crops.',
        'fertilizer': 'Balanced NPK. Potassium strengthens resistance.',
    },
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': {
        'severity': 'critical',
        'treatment': 'No chemical cure. Remove infected plants immediately. Control whitefly vector with Imidacloprid.',
        'prevention': 'Use virus-resistant varieties. Use reflective mulch to repel whiteflies. Yellow sticky traps.',
        'fertilizer': 'Maintain balanced nutrition. Healthy plants resist infection better.',
    },
    'Tomato___Tomato_mosaic_virus': {
        'severity': 'high',
        'treatment': 'No chemical cure. Remove infected plants. Disinfect hands and tools with milk solution.',
        'prevention': 'Use resistant varieties. Disinfect tools. Avoid tobacco use near plants (TMV in tobacco).',
        'fertilizer': 'Balanced nutrition. Do not over-fertilize with nitrogen.',
    },
}

# Default treatment for unknown diseases
DEFAULT_TREATMENT = {
    'severity': 'unknown',
    'treatment': 'Consult a local agricultural extension officer for proper diagnosis.',
    'prevention': 'Maintain good crop hygiene. Rotate crops. Use certified seeds.',
    'fertilizer': 'Apply balanced NPK fertilizer based on soil test results.',
}

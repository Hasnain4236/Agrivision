# 🌱 AgriVision API Documentation

## Base URL

```
http://localhost:8000
```

Interactive Swagger docs: [http://localhost:8000/docs](http://localhost:8000/docs)  
ReDoc: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## Authentication

Currently open access (no API key required). In production, add token-based auth.

---

## Endpoints

### 1. 🔬 Plant Disease Detection

**POST** `/api/v1/detect`

Upload a plant image to detect diseases.

| Parameter    | Type   | Location | Required | Description                     |
|-------------|--------|----------|----------|---------------------------------|
| image       | file   | body     | ✅       | Plant image (JPEG, PNG, max 10MB) |
| confidence  | float  | query    | ❌       | Min confidence threshold (0.1–1.0, default 0.25) |

**Example:**
```bash
curl -X POST "http://localhost:8000/api/v1/detect?confidence=0.3" \
  -F "image=@leaf_photo.jpg"
```

**Response:**
```json
{
  "success": true,
  "image_size": {"width": 640, "height": 480},
  "detections": [
    {
      "crop": "Tomato",
      "condition": "Early Blight",
      "is_healthy": false,
      "confidence": 87.3,
      "bounding_box": {"x1": 102.5, "y1": 80.0, "x2": 450.3, "y2": 390.7}
    }
  ],
  "count": 1,
  "processing_time_ms": 45.2
}
```

---

### 2. 🌍 Soil Intelligence

**GET** `/api/v1/soil/{lat}/{lon}`

Get comprehensive soil data for any GPS coordinate on Earth.

| Parameter | Type  | Required | Description            |
|-----------|-------|----------|------------------------|
| lat       | float | ✅       | Latitude (-90 to 90)  |
| lon       | float | ✅       | Longitude (-180 to 180) |

**Example:**
```bash
curl "http://localhost:8000/api/v1/soil/30.157/71.524"
```

**Response:**
```json
{
  "success": true,
  "location": {"latitude": 30.157, "longitude": 71.524},
  "properties": {
    "clay": {"value": 25.0, "unit": "%"},
    "sand": {"value": 40.0, "unit": "%"},
    "silt": {"value": 35.0, "unit": "%"},
    "ph": {"value": 6.5, "unit": "pH"},
    "organic_carbon": {"value": 15.0, "unit": "g/kg"},
    "nitrogen": {"value": 1.0, "unit": "g/kg"},
    "bulk_density": {"value": 1.4, "unit": "g/cm³"}
  },
  "classification": {
    "texture": "Loam",
    "health_score": {
      "overall_score": 72.5,
      "ph_score": 100,
      "organic_carbon_score": 75.0,
      "texture_score": 55.0,
      "rating": "Good"
    }
  },
  "recommendations": {
    "suitable_crops": ["Rice", "Corn", "Wheat", "Potato", "Tomato"],
    "fertilizer_advice": [
      {
        "issue": "Moderate organic carbon",
        "action": "Maintain with crop residue incorporation and mulching",
        "priority": "medium"
      }
    ]
  },
  "source": "ISRIC SoilGrids 2.0",
  "depth": "0-5cm"
}
```

---

### 3. 💊 Treatment Recommendation

**POST** `/api/v1/recommend`

Get treatment recommendations for a detected disease.

**Request Body:**
```json
{
  "disease_name": "tomato_early_blight",
  "confidence": 0.85,
  "latitude": 30.157,
  "longitude": 71.524
}
```

**Response:**
```json
{
  "success": true,
  "recommendation": {
    "crop": "Tomato",
    "disease": "Early Blight",
    "confidence": 85.0,
    "severity": "medium",
    "immediate_action": "Apply Chlorothalonil or copper fungicide. Remove lower leaves.",
    "prevention": "Stake plants for air circulation. Mulch. Rotate crops.",
    "fertilizer": "Balanced NPK with extra potassium.",
    "soil_specific_advice": "💧 Clay soil retains water. Ensure good drainage.",
    "urgency": "moderate"
  }
}
```

---

### 4. 🔬💊 Full Pipeline (Detect + Recommend)

**POST** `/api/v1/detect-and-recommend`

Upload an image and get both detection results AND treatment recommendations in one call.

| Parameter   | Type  | Location | Required | Description                     |
|------------|-------|----------|----------|---------------------------------|
| image      | file  | body     | ✅       | Plant image                     |
| latitude   | float | query    | ❌       | GPS latitude for soil-aware advice |
| longitude  | float | query    | ❌       | GPS longitude for soil-aware advice |
| confidence | float | query    | ❌       | Min confidence (default 0.25)   |

---

### 5. ❤️ Health Check

**GET** `/api/v1/health`

```json
{
  "status": "healthy",
  "version": "2.0.0",
  "model_loaded": true,
  "services": {
    "vision_engine": "ready",
    "geo_engine": "ready",
    "recommendation_engine": "ready"
  }
}
```

---

### 6. 📋 List Classes

**GET** `/api/v1/classes`

Returns all supported disease classes and their IDs.

---

## Supported Disease Classes

| ID | Class Name              | Crop    | Condition         |
|----|------------------------|---------|-------------------|
| 0  | corn_leaf_blight       | Corn    | Leaf Blight       |
| 1  | corn_rust              | Corn    | Rust              |
| 2  | corn_healthy           | Corn    | Healthy           |
| 3  | potato_early_blight    | Potato  | Early Blight      |
| 4  | potato_late_blight     | Potato  | Late Blight       |
| 5  | potato_healthy         | Potato  | Healthy           |
| 6  | tomato_bacterial_spot  | Tomato  | Bacterial Spot    |
| 7  | tomato_early_blight    | Tomato  | Early Blight      |
| 8  | tomato_late_blight     | Tomato  | Late Blight       |
| 9  | tomato_leaf_mold       | Tomato  | Leaf Mold         |
| 10 | tomato_septoria_leaf_spot | Tomato | Septoria Leaf Spot |
| 11 | tomato_healthy         | Tomato  | Healthy           |
| 12 | apple_scab             | Apple   | Scab              |
| 13 | apple_black_rot        | Apple   | Black Rot         |
| 14 | apple_healthy          | Apple   | Healthy           |
| 15 | grape_black_rot        | Grape   | Black Rot         |
| 16 | grape_esca             | Grape   | Esca              |
| 17 | grape_healthy          | Grape   | Healthy           |
| 18 | rice_blast             | Rice    | Blast             |
| 19 | rice_brown_spot        | Rice    | Brown Spot        |
| 20 | rice_healthy           | Rice    | Healthy           |
| 21 | wheat_rust             | Wheat   | Rust              |
| 22 | wheat_septoria         | Wheat   | Septoria          |
| 23 | wheat_healthy          | Wheat   | Healthy           |

---

## Error Responses

All errors follow this format:

```json
{
  "success": false,
  "error": "Error description",
  "detail": "Additional details (optional)"
}
```

| Code | Meaning                    |
|------|----------------------------|
| 400  | Bad request / invalid input |
| 422  | Validation error           |
| 500  | Server error               |

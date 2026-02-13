# 🌱 AgriVision: Global Plant & Soil Intelligence System

> **AI-powered agricultural intelligence for farmers worldwide.**  
> Combining on-device computer vision with geospatial soil intelligence.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![YOLOv11](https://img.shields.io/badge/YOLO-v11--Nano-green)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-teal?logo=fastapi)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Tests](https://img.shields.io/badge/Tests-285%20passed-brightgreen?logo=pytest)
![Coverage](https://img.shields.io/badge/Coverage-99.7%25-brightgreen?logo=codecov)
![Lint](https://img.shields.io/badge/Lint-Ruff%20✓-green?logo=ruff)

---

## 🎯 What is AgriVision?

AgriVision is a **farmer-centric AI platform** that provides:

1. **🔬 Plant Disease Detection** — Snap a photo → instant diagnosis using YOLOv11
2. **🌍 Soil Intelligence** — Enter GPS coordinates → get soil pH, clay%, organic carbon data from SoilGrids 2.0
3. **💊 Treatment Recommendations** — AI-powered fertilizer & treatment suggestions
4. **📱 Offline-First** — Works without internet on mobile devices via TFLite

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────┐
│                   AgriVision                     │
├──────────────┬──────────────┬───────────────────┤
│  Vision      │  Geo-Spatial │  Recommendation   │
│  Engine      │  Engine      │  Engine           │
│  (YOLOv11)   │  (SoilGrids) │  (Rule + ML)      │
├──────────────┴──────────────┴───────────────────┤
│              FastAPI Backend                      │
├──────────────┬──────────────────────────────────┤
│  React Web   │  Flutter Mobile (TFLite)          │
└──────────────┴──────────────────────────────────┘
```

## 📁 Project Structure

```
AgriVision/
├── data/
│   ├── raw/                  # Downloaded datasets
│   ├── processed/            # Cleaned & YOLO-formatted data
│   └── soil_cache/           # Offline soil map storage
├── models/
│   ├── yolo11n.pt            # Pre-trained base model
│   └── production_v1.tflite  # Final mobile model
├── src/
│   ├── 01_prepare_data.py    # Data cleaning & preparation
│   ├── 02_train_model.py     # YOLOv11 training engine
│   ├── 03_geo_engine.py      # SoilGrids API connector
│   ├── 04_recommendation.py  # Treatment recommendation engine
│   ├── api/
│   │   ├── main.py           # FastAPI application
│   │   ├── routes.py         # API endpoints
│   │   └── schemas.py        # Pydantic models
│   └── utils/
│       ├── config.py         # Global configuration
│       └── helpers.py        # Utility functions
├── tests/                    # Unit & integration tests
├── docs/                     # Documentation
├── requirements.txt          # Python dependencies
├── skills.md                 # Project skills & capabilities
└── README.md
```

## 🚀 Quick Start

```bash
# 1. Clone and setup
git clone <repo-url>
cd Agriculture_tool

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Prepare data
python src/01_prepare_data.py

# 5. Train model
python src/02_train_model.py

# 6. Start API server
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

## 🧪 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/detect` | Upload image for plant disease detection |
| GET | `/api/v1/soil/{lat}/{lon}` | Get soil data for coordinates |
| POST | `/api/v1/soil` | Get soil data (POST variant) |
| POST | `/api/v1/recommend` | Get treatment recommendations |
| POST | `/api/v1/detect-and-recommend` | Full pipeline: detect + recommend |
| GET | `/api/v1/health` | Health check |
| GET | `/api/v1/classes` | List supported disease classes |
| GET | `/api/v1/metrics` | API usage metrics |

## 📊 Target Metrics

- **mAP > 70%** on plant disease detection
- **< 100ms** inference on mobile (TFLite)
- **Global coverage** for soil data
- **Offline capability** for rural deployment

## 🧪 Testing & Code Quality

**285 tests** | **99.7% coverage** | **0 lint issues**

```bash
# Run tests
python -m pytest

# Run with coverage report
python -m pytest --cov=src --cov-report=term-missing

# Generate HTML coverage report
python -m pytest --cov=src --cov-report=html
# Open htmlcov/index.html in your browser

# Lint with Ruff
ruff check src/ tests/
```

| Module | Coverage |
|--------|----------|
| `auth.py` | 100% |
| `helpers.py` | 100% |
| `schemas.py` | 100% |
| `config.py` | 100% |
| `main.py` | 100% |
| `middleware.py` | 100% |
| `04_recommendation.py` | 100% |
| `01_prepare_data.py` | 100% |
| `routes.py` | 99% |
| `03_geo_engine.py` | 99% |

## 🤝 Contributing

This project is designed for the welfare of farmers worldwide. Contributions are welcome!

## 📄 License

MIT License — Free for everyone, especially farmers. 🌾

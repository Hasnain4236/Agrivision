# 🌱 AgriVision: Global Plant & Soil Intelligence System

> **AI-powered agricultural intelligence for farmers worldwide.**  
> **Try it:** https://agrivision-brown-iota.vercel.app  
> Combining on-device computer vision with geospatial soil intelligence.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![YOLOv11](https://img.shields.io/badge/YOLO-v11--Nano-green)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-teal?logo=fastapi)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Tests](https://img.shields.io/badge/Tests-337%20passed-brightgreen?logo=pytest)
![Coverage](https://img.shields.io/badge/Coverage-90%25-brightgreen?logo=codecov)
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

## 🚀 Quick Start — run the web app

The trained 38-class model ships in the repo (`Yolo_model/best.pt`), so no training is needed.

```bash
git clone https://github.com/Hasnain4236/Agrivision
cd Agrivision
python -m venv venv
# Windows: venv\Scripts\activate     Linux/macOS: source venv/bin/activate
pip install -r requirements-serve.txt   # only what serving needs (requirements.txt = full training stack)

cp .env.example .env                    # optional: add OPENROUTER_API_KEY for the AI helper
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** and go to **Scan My Crop**: pick a photo (**Gallery**) or take one (**Camera**).

### 📱 Use it from your phone
1. Connect the phone to the **same Wi-Fi** as the computer running the server.
2. Find the computer's Wi-Fi IP (`ipconfig` on Windows, `ip addr` on Linux) and open
   `http://<that-ip>:8000` on the phone.
3. If it doesn't load: allow Python through the firewall, and check that a VPN or
   "client isolation" on the Wi-Fi isn't blocking devices from reaching each other.

Phone photos are shrunk to 1280 px in the browser before upload (fast on mobile data;
the model only looks at 640 px anyway). Over plain `http://` on a phone, the browser
blocks GPS and voice input, so soil-aware advice and the mic only work on `localhost`
or over HTTPS.

### 🤖 AI helper (chat + "What this means for you")
- With `OPENROUTER_API_KEY` in `.env`: uses OpenRouter's free models (the list is read
  live from OpenRouter, preferred ones first; override with `OPENROUTER_MODELS`).
- Without a key, or if every free model fails: uses a local **Ollama** model
  (`OLLAMA_MODEL`, default `qwen3.5:2b-q4_K_M`). Small local models are weak in Urdu.
- Neither available: the app works without the AI parts and says the helper isn't set up.

### 🔬 Getting good results
The model was trained mostly on single leaves photographed up close (PlantVillage).
Photograph **one leaf filling the frame, in daylight**. Whole-plant or field shots, and
photos that aren't plants, can give confident wrong answers. Results below the
"Detection Sensitivity" setting (default 50%) are hidden; if nothing passes, the app
asks for a better photo instead of calling the plant healthy.

### 🐳 Docker
```bash
docker compose up -d --build      # app via nginx on http://localhost, API on :8000
```
The image uses CPU-only PyTorch; `.env` is passed at run time, never copied into the image.

### ▲ Vercel (live demo)
**Live:** https://agrivision-brown-iota.vercel.app

PyTorch doesn't fit Vercel's 500 MB Python limit, so the deployed app runs the same model
exported to ONNX (`Yolo_model/best.onnx`) on onnxruntime — predictions are identical.
```bash
python scripts/build_vercel.py          # assembles deploy/agrivision/ (slim bundle)
cd deploy/agrivision
vercel env add OPENROUTER_API_KEY production   # once, for the AI helper
vercel deploy --prod
```

### 🧠 Training (optional)
```bash
pip install -r requirements.txt
python src/01_prepare_data.py
python src/02_train_model.py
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

**337 tests** | **90% coverage** | **Ruff clean** (config in `ruff.toml`, ruff pinned to 0.17.4)

```bash
python -m pytest                                   # run tests
python -m pytest --cov=src --cov-report=term-missing
ruff check src/ tests/                             # lint
```

## 🤝 Contributing

This project is designed for the welfare of farmers worldwide. Contributions are welcome!

## 📄 License

MIT License — Free for everyone, especially farmers. 🌾

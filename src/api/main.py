"""
AgriVision - FastAPI Application
==================================
Main entry point for the AgriVision API server.

Run with:
    uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
"""
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

# Ensure src is in path
sys.path.insert(0, str(Path(__file__).parent.parent))

from api.middleware import RateLimitMiddleware, RequestLoggingMiddleware
from api.routes import router
from utils.config import API_DESCRIPTION, API_HOST, API_PORT, API_TITLE


# ============================================
# LIFESPAN (replaces deprecated on_event)
# ============================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown logic."""
    logger.info("🚀 AgriVision API starting up...")
    logger.info(f"📡 Server: http://{API_HOST}:{API_PORT}")
    logger.info(f"📚 Docs: http://{API_HOST}:{API_PORT}/docs")

    # Eagerly load all engines so /health reports them as ready
    from api.routes import get_geo_engine, get_rec_engine, get_yolo_model
    try:
        get_yolo_model()
        logger.info("✅ Vision engine loaded")
    except Exception as e:
        logger.error(f"❌ Vision engine failed: {e}")
    try:
        get_geo_engine()
        logger.info("✅ Geo engine loaded")
    except Exception as e:
        logger.error(f"❌ Geo engine failed: {e}")
    try:
        get_rec_engine()
        logger.info("✅ Recommendation engine loaded")
    except Exception as e:
        logger.error(f"❌ Recommendation engine failed: {e}")

    logger.info("🌱 Ready to serve farmers!")
    yield
    logger.info("👋 AgriVision API shutting down...")


# ============================================
# APP INITIALIZATION
# ============================================
app = FastAPI(
    title=API_TITLE,
    description=f"""
# 🌱 {API_TITLE}

{API_DESCRIPTION}

## Features
- **🔬 Plant Disease Detection** — Upload a photo, get instant diagnosis
- **🌍 Soil Intelligence** — Global soil data from ISRIC SoilGrids 2.0
- **💊 Treatment Recommendations** — AI-powered treatment & fertilizer advice
- **📱 Mobile-Ready** — Optimized for low-bandwidth and offline use

## Architecture
- **Vision Engine**: YOLOv11-Nano (Ultralytics)
- **Geo Engine**: ISRIC SoilGrids 2.0
- **Recommendation Engine**: Rule-based + ML-assisted

---
*Built for the welfare of farmers worldwide 🌾*
    """,
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ============================================
# MIDDLEWARE (order matters: last added = first executed)
# ============================================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to specific domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(RateLimitMiddleware)

# ============================================
# ROUTES
# ============================================
app.include_router(router)


@app.get("/api", tags=["AgriVision"])
async def api_info():
    """Machine-readable API overview (the web app itself is served at /)."""
    prefix = "/api/v1"
    return {
        "name": API_TITLE,
        "message": f"🌱 Welcome to {API_TITLE} — upload a leaf photo to {prefix}/detect-and-recommend",
        "version": "2.0.0",
        "documentation": "/docs",
        "endpoints": {
            "detect": f"{prefix}/detect",
            "soil": f"{prefix}/soil/{{lat}}/{{lon}}",
            "recommend": f"{prefix}/recommend",
            "full_pipeline": f"{prefix}/detect-and-recommend",
            "health": f"{prefix}/health",
            "classes": f"{prefix}/classes",
            "metrics": f"{prefix}/metrics",
            "chat": f"{prefix}/chat",
        },
    }


# Serve frontend static files
FRONTEND_DIR = Path(__file__).parent.parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", tags=["Frontend"])
    async def serve_frontend():
        """Serve the AgriVision web dashboard at root URL."""
        return FileResponse(str(FRONTEND_DIR / "index.html"))

    @app.get("/app", tags=["Frontend"])
    async def serve_frontend_alias():
        """Alias — also serve dashboard at /app."""
        return FileResponse(str(FRONTEND_DIR / "index.html"))


# ============================================
# MAIN (for direct execution)
# ============================================
if __name__ == "__main__":
    import uvicorn
    
    logger.info(f"🌱 Starting AgriVision API on {API_HOST}:{API_PORT}")
    
    uvicorn.run(
        "main:app",
        host=API_HOST,
        port=API_PORT,
        reload=True,
        log_level="info",
    )

"""
AgriVision - Geospatial Soil Intelligence Engine
==================================================
Multi-source soil data with graceful failover:
  Source 1: ISRIC SoilGrids 2.0 Properties API (primary)
  Source 2: SoilGrids WRB Classification → estimated properties
  Source 3: Built-in Regional Soil Database (24 agricultural regions)
  Fallback: Global average soil estimates

Features:
  - Global soil property retrieval (pH, Clay, Sand, SOC, Nitrogen)
  - Soil texture classification (USDA triangle)
  - Soil health scoring
  - Local caching for offline use
  - Crop suitability recommendations
"""
import json
import math
import time
import sqlite3
from pathlib import Path
from typing import Optional
from loguru import logger

import sys
sys.path.append(str(Path(__file__).parent))
from utils.config import (
    SOIL_PROPERTIES, SOILGRIDS_BASE_URL,
    SOIL_CACHE_DIR
)
from utils.helpers import (
    classify_soil_texture, get_soil_health_score, ensure_dir, timer
)


# ============================================
# WRB SOIL CLASS → ESTIMATED PROPERTIES
# ============================================
# Typical property values for WRB Reference Soil Groups
# Sources: FAO World Soil Resources Report, HWSD v1.2, literature
# Keys: clay (g/kg), sand (g/kg), silt (g/kg), phh2o (pH*10),
#        soc (dg/kg), nitrogen (cg/kg), bdod (cg/cm³)
WRB_SOIL_ESTIMATES = {
    'Acrisols':     {'clay': 350, 'sand': 350, 'silt': 300, 'phh2o': 50, 'soc': 120, 'nitrogen': 80,  'bdod': 140},
    'Alisols':      {'clay': 400, 'sand': 300, 'silt': 300, 'phh2o': 48, 'soc': 100, 'nitrogen': 70,  'bdod': 135},
    'Andosols':     {'clay': 200, 'sand': 400, 'silt': 400, 'phh2o': 55, 'soc': 300, 'nitrogen': 200, 'bdod': 80},
    'Arenosols':    {'clay': 50,  'sand': 850, 'silt': 100, 'phh2o': 60, 'soc': 30,  'nitrogen': 20,  'bdod': 155},
    'Calcisols':    {'clay': 250, 'sand': 350, 'silt': 400, 'phh2o': 80, 'soc': 80,  'nitrogen': 60,  'bdod': 145},
    'Cambisols':    {'clay': 250, 'sand': 350, 'silt': 400, 'phh2o': 62, 'soc': 150, 'nitrogen': 100, 'bdod': 135},
    'Chernozems':   {'clay': 300, 'sand': 250, 'silt': 450, 'phh2o': 70, 'soc': 350, 'nitrogen': 250, 'bdod': 120},
    'Cryosols':     {'clay': 200, 'sand': 400, 'silt': 400, 'phh2o': 55, 'soc': 400, 'nitrogen': 200, 'bdod': 90},
    'Durisols':     {'clay': 200, 'sand': 500, 'silt': 300, 'phh2o': 75, 'soc': 50,  'nitrogen': 40,  'bdod': 155},
    'Ferralsols':   {'clay': 500, 'sand': 300, 'silt': 200, 'phh2o': 50, 'soc': 150, 'nitrogen': 100, 'bdod': 120},
    'Fluvisols':    {'clay': 250, 'sand': 350, 'silt': 400, 'phh2o': 70, 'soc': 120, 'nitrogen': 90,  'bdod': 130},
    'Gleysols':     {'clay': 300, 'sand': 300, 'silt': 400, 'phh2o': 60, 'soc': 200, 'nitrogen': 150, 'bdod': 110},
    'Gypsisols':    {'clay': 150, 'sand': 500, 'silt': 350, 'phh2o': 78, 'soc': 40,  'nitrogen': 30,  'bdod': 150},
    'Histosols':    {'clay': 150, 'sand': 300, 'silt': 350, 'phh2o': 50, 'soc': 800, 'nitrogen': 400, 'bdod': 50},
    'Kastanozems':  {'clay': 280, 'sand': 300, 'silt': 420, 'phh2o': 72, 'soc': 250, 'nitrogen': 180, 'bdod': 125},
    'Leptosols':    {'clay': 200, 'sand': 400, 'silt': 400, 'phh2o': 65, 'soc': 200, 'nitrogen': 120, 'bdod': 110},
    'Lixisols':     {'clay': 300, 'sand': 400, 'silt': 300, 'phh2o': 58, 'soc': 80,  'nitrogen': 60,  'bdod': 145},
    'Luvisols':     {'clay': 300, 'sand': 300, 'silt': 400, 'phh2o': 65, 'soc': 120, 'nitrogen': 90,  'bdod': 140},
    'Nitisols':     {'clay': 450, 'sand': 250, 'silt': 300, 'phh2o': 55, 'soc': 150, 'nitrogen': 100, 'bdod': 125},
    'Phaeozems':    {'clay': 280, 'sand': 300, 'silt': 420, 'phh2o': 66, 'soc': 280, 'nitrogen': 200, 'bdod': 125},
    'Planosols':    {'clay': 350, 'sand': 300, 'silt': 350, 'phh2o': 58, 'soc': 100, 'nitrogen': 70,  'bdod': 140},
    'Plinthosols':  {'clay': 400, 'sand': 300, 'silt': 300, 'phh2o': 52, 'soc': 100, 'nitrogen': 70,  'bdod': 135},
    'Podzols':      {'clay': 100, 'sand': 600, 'silt': 300, 'phh2o': 45, 'soc': 250, 'nitrogen': 120, 'bdod': 100},
    'Regosols':     {'clay': 150, 'sand': 500, 'silt': 350, 'phh2o': 68, 'soc': 60,  'nitrogen': 40,  'bdod': 150},
    'Solonchaks':   {'clay': 250, 'sand': 350, 'silt': 400, 'phh2o': 82, 'soc': 50,  'nitrogen': 35,  'bdod': 145},
    'Solonetz':     {'clay': 350, 'sand': 300, 'silt': 350, 'phh2o': 85, 'soc': 60,  'nitrogen': 40,  'bdod': 140},
    'Stagnosols':   {'clay': 300, 'sand': 300, 'silt': 400, 'phh2o': 58, 'soc': 150, 'nitrogen': 100, 'bdod': 130},
    'Umbrisols':    {'clay': 200, 'sand': 350, 'silt': 450, 'phh2o': 48, 'soc': 300, 'nitrogen': 180, 'bdod': 100},
    'Vertisols':    {'clay': 550, 'sand': 150, 'silt': 300, 'phh2o': 72, 'soc': 100, 'nitrogen': 80,  'bdod': 130},
    'Technosols':   {'clay': 200, 'sand': 400, 'silt': 400, 'phh2o': 70, 'soc': 80,  'nitrogen': 50,  'bdod': 140},
}

# ============================================
# REGIONAL SOIL DATABASE (HWSD / FAO estimates)
# ============================================
# Each region: (lat_min, lat_max, lon_min, lon_max, name, properties)
# Properties in SoilGrids native units
REGIONAL_SOIL_DB = [
    # --- South Asia ---
    (25.0, 32.0, 73.0, 82.0, 'Indo-Gangetic Plain',
     {'clay': 250, 'sand': 350, 'silt': 400, 'phh2o': 78, 'soc': 80, 'nitrogen': 60, 'bdod': 145}),
    (15.0, 25.0, 73.0, 80.0, 'Deccan Plateau',
     {'clay': 400, 'sand': 250, 'silt': 350, 'phh2o': 72, 'soc': 60, 'nitrogen': 50, 'bdod': 140}),
    (25.0, 35.0, 68.0, 78.0, 'Punjab-Sindh',
     {'clay': 220, 'sand': 420, 'silt': 360, 'phh2o': 80, 'soc': 50, 'nitrogen': 40, 'bdod': 150}),
    (20.0, 28.0, 80.0, 90.0, 'Eastern India-Bangladesh',
     {'clay': 280, 'sand': 300, 'silt': 420, 'phh2o': 65, 'soc': 120, 'nitrogen': 80, 'bdod': 135}),
    (5.0, 10.0, 76.0, 82.0, 'Southern India-Kerala-TN',
     {'clay': 350, 'sand': 300, 'silt': 350, 'phh2o': 58, 'soc': 100, 'nitrogen': 70, 'bdod': 130}),
    # --- East Asia ---
    (30.0, 42.0, 108.0, 122.0, 'North China Plain',
     {'clay': 200, 'sand': 400, 'silt': 400, 'phh2o': 75, 'soc': 100, 'nitrogen': 80, 'bdod': 140}),
    (22.0, 32.0, 100.0, 122.0, 'Yangtze-South China',
     {'clay': 300, 'sand': 300, 'silt': 400, 'phh2o': 58, 'soc': 150, 'nitrogen': 100, 'bdod': 130}),
    (32.0, 45.0, 128.0, 145.0, 'Japan-Korea',
     {'clay': 280, 'sand': 300, 'silt': 420, 'phh2o': 55, 'soc': 200, 'nitrogen': 130, 'bdod': 100}),
    # --- Southeast Asia ---
    (5.0, 22.0, 95.0, 110.0, 'Mainland SE Asia',
     {'clay': 350, 'sand': 300, 'silt': 350, 'phh2o': 55, 'soc': 120, 'nitrogen': 80, 'bdod': 130}),
    (-8.0, 6.0, 95.0, 140.0, 'Maritime SE Asia',
     {'clay': 400, 'sand': 280, 'silt': 320, 'phh2o': 50, 'soc': 150, 'nitrogen': 100, 'bdod': 120}),
    # --- Americas ---
    (37.0, 48.0, -100.0, -82.0, 'US Midwest Corn Belt',
     {'clay': 280, 'sand': 300, 'silt': 420, 'phh2o': 65, 'soc': 300, 'nitrogen': 200, 'bdod': 125}),
    (30.0, 37.0, -100.0, -80.0, 'US Southeast',
     {'clay': 200, 'sand': 500, 'silt': 300, 'phh2o': 58, 'soc': 100, 'nitrogen': 70, 'bdod': 145}),
    (32.0, 48.0, -125.0, -100.0, 'US West',
     {'clay': 200, 'sand': 450, 'silt': 350, 'phh2o': 72, 'soc': 80, 'nitrogen': 60, 'bdod': 145}),
    (48.0, 60.0, -120.0, -80.0, 'Canadian Prairies',
     {'clay': 250, 'sand': 350, 'silt': 400, 'phh2o': 68, 'soc': 250, 'nitrogen': 180, 'bdod': 130}),
    (-35.0, -15.0, -55.0, -40.0, 'Brazil Southeast-Cerrado',
     {'clay': 400, 'sand': 350, 'silt': 250, 'phh2o': 52, 'soc': 120, 'nitrogen': 80, 'bdod': 130}),
    (-40.0, -22.0, -70.0, -55.0, 'Argentina Pampas',
     {'clay': 250, 'sand': 300, 'silt': 450, 'phh2o': 65, 'soc': 250, 'nitrogen': 180, 'bdod': 125}),
    # --- Europe ---
    (44.0, 56.0, -5.0, 20.0, 'Western Europe',
     {'clay': 250, 'sand': 350, 'silt': 400, 'phh2o': 65, 'soc': 180, 'nitrogen': 120, 'bdod': 135}),
    (44.0, 60.0, 20.0, 50.0, 'Eastern Europe-Ukraine-Russia',
     {'clay': 300, 'sand': 250, 'silt': 450, 'phh2o': 68, 'soc': 300, 'nitrogen': 200, 'bdod': 120}),
    # --- Africa ---
    (25.0, 37.0, -10.0, 12.0, 'North Africa-Maghreb',
     {'clay': 250, 'sand': 400, 'silt': 350, 'phh2o': 78, 'soc': 50, 'nitrogen': 35, 'bdod': 150}),
    (-5.0, 15.0, 10.0, 40.0, 'Sub-Saharan West-Central Africa',
     {'clay': 300, 'sand': 400, 'silt': 300, 'phh2o': 55, 'soc': 100, 'nitrogen': 70, 'bdod': 135}),
    (-35.0, -22.0, 25.0, 35.0, 'South Africa',
     {'clay': 250, 'sand': 450, 'silt': 300, 'phh2o': 60, 'soc': 80, 'nitrogen': 55, 'bdod': 145}),
    # --- Oceania ---
    (-38.0, -25.0, 140.0, 154.0, 'SE Australia',
     {'clay': 250, 'sand': 450, 'silt': 300, 'phh2o': 62, 'soc': 100, 'nitrogen': 70, 'bdod': 140}),
    # --- Middle East ---
    (30.0, 38.0, 36.0, 50.0, 'Fertile Crescent',
     {'clay': 300, 'sand': 300, 'silt': 400, 'phh2o': 78, 'soc': 60, 'nitrogen': 45, 'bdod': 145}),
    (23.0, 32.0, 25.0, 36.0, 'Nile Valley',
     {'clay': 350, 'sand': 250, 'silt': 400, 'phh2o': 75, 'soc': 70, 'nitrogen': 55, 'bdod': 140}),
]

# Ultimate fallback: global average
GLOBAL_AVERAGE_SOIL = {
    'clay': 250, 'sand': 380, 'silt': 370, 'phh2o': 65,
    'soc': 120, 'nitrogen': 80, 'bdod': 135,
}


class SoilDatabase:
    """Local SQLite cache for soil data (offline-first architecture)."""
    
    def __init__(self, db_path: str = None):
        if db_path is None:
            ensure_dir(SOIL_CACHE_DIR)
            db_path = str(SOIL_CACHE_DIR / "soil_cache.db")
        
        self.db_path = db_path
        self._init_db()
    
    def _init_db(self):
        """Initialize the SQLite database schema."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS soil_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    latitude REAL NOT NULL,
                    longitude REAL NOT NULL,
                    data TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    UNIQUE(latitude, longitude)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_coordinates 
                ON soil_cache(latitude, longitude)
            """)
    
    def get(self, lat: float, lon: float, max_age_hours: int = 720) -> Optional[dict]:
        """Retrieve cached soil data if fresh enough (default: 30 days)."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT data, timestamp FROM soil_cache WHERE latitude=? AND longitude=?",
                (round(lat, 3), round(lon, 3))
            ).fetchone()
            
            if row:
                age_hours = (time.time() - row[1]) / 3600
                if age_hours < max_age_hours:
                    return json.loads(row[0])
        return None
    
    def save(self, lat: float, lon: float, data: dict):
        """Save soil data to local cache."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO soil_cache (latitude, longitude, data, timestamp)
                   VALUES (?, ?, ?, ?)""",
                (round(lat, 3), round(lon, 3), json.dumps(data), time.time())
            )


class GeoEngine:
    """
    Multi-source geospatial soil intelligence engine.
    
    Data sources (in priority order):
    1. SoilGrids 2.0 Properties API — real measured/modelled values
    2. SoilGrids WRB Classification → estimated properties from lookup table
    3. Regional Soil Database — 24 major agricultural regions with HWSD/FAO estimates
    4. Global average soil — ultimate fallback
    """
    
    def __init__(self):
        self.cache = SoilDatabase()
        self.base_url = SOILGRIDS_BASE_URL
    
    @timer
    def get_soil_data(self, lat: float, lon: float, use_cache: bool = True) -> dict:
        """
        Fetch comprehensive soil data for a location using multi-source failover.
        
        Args:
            lat: Latitude (-90 to 90)
            lon: Longitude (-180 to 180)
            use_cache: Whether to check local cache first
        
        Returns:
            Dictionary with soil properties, texture classification, and health score
        """
        if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
            raise ValueError(f"Invalid coordinates: lat={lat}, lon={lon}")
        
        # Check cache first (offline-first)
        if use_cache:
            cached = self.cache.get(lat, lon)
            if cached:
                logger.info(f"📦 Using cached soil data for ({lat}, {lon})")
                return cached
        
        logger.info(f"🌍 Querying soil data for ({lat}, {lon})...")
        
        # --- Source 1: SoilGrids Properties API ---
        raw_data = self._fetch_soilgrids(lat, lon)
        if raw_data is not None and self._has_valid_values(raw_data):
            logger.info("✅ Source 1: SoilGrids properties API returned valid data")
            result = self._process_soil_data(raw_data, lat, lon, source='ISRIC SoilGrids 2.0')
            self.cache.save(lat, lon, result)
            return result
        
        # --- Source 2: SoilGrids WRB Classification ---
        logger.info("🔄 Source 1 failed/empty, trying WRB classification...")
        wrb_data = self._fetch_soilgrids_classification(lat, lon)
        if wrb_data is not None:
            estimated = self._process_wrb_classification(wrb_data)
            if estimated is not None:
                logger.info(f"✅ Source 2: WRB classification → estimated properties")
                # Wrap in SoilGrids-like format for _process_soil_data
                fake_raw = self._estimates_to_raw_format(estimated)
                wrb_class = wrb_data.get('wrb_class_name', 'Unknown')
                result = self._process_soil_data(
                    fake_raw, lat, lon,
                    source=f'WRB Classification ({wrb_class})'
                )
                self.cache.save(lat, lon, result)
                return result
        
        # --- Source 3: Regional Soil Database ---
        logger.info("🔄 Source 2 failed, trying regional database...")
        regional = self._get_regional_estimate(lat, lon)
        if regional is not None:
            region_name, props = regional
            logger.info(f"✅ Source 3: Regional database ({region_name})")
            fake_raw = self._estimates_to_raw_format(props)
            result = self._process_soil_data(
                fake_raw, lat, lon,
                source=f'Regional Estimate ({region_name})'
            )
            self.cache.save(lat, lon, result)
            return result
        
        # --- Source 4: Global average fallback ---
        logger.warning("⚠️ All sources failed, using global average")
        fake_raw = self._estimates_to_raw_format(GLOBAL_AVERAGE_SOIL)
        result = self._process_soil_data(
            fake_raw, lat, lon,
            source='Global Average (no specific data available)'
        )
        result['note'] = 'No region-specific data available. Conduct a local soil test for accurate results.'
        self.cache.save(lat, lon, result)
        return result

    # --------------------------------------------------
    # Source 1: SoilGrids Properties API
    # --------------------------------------------------
    def _fetch_soilgrids(self, lat: float, lon: float) -> Optional[dict]:
        """Fetch soil data from ISRIC SoilGrids 2.0 REST API."""
        import requests
        
        properties = list(SOIL_PROPERTIES.keys())
        depths = ["0-5cm"]
        values = ["mean"]
        
        url = f"{self.base_url}/properties/query"
        params = {
            'lat': lat, 'lon': lon,
            'property': properties,
            'depth': depths,
            'value': values,
        }
        
        try:
            response = requests.get(url, params=params, timeout=30)
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 404:
                logger.warning(f"📍 No soil data for ({lat}, {lon}) — possibly ocean/ice")
                return None
            else:
                logger.error(f"❌ SoilGrids properties API error: {response.status_code}")
                return None
        except requests.exceptions.ConnectionError:
            logger.warning("📡 No internet connection. Using offline mode.")
            return None
        except requests.exceptions.Timeout:
            logger.warning("⏱️ SoilGrids API timeout. Using offline mode.")
            return None
        except Exception as e:
            logger.error(f"❌ Error fetching soil data: {e}")
            return None

    def _has_valid_values(self, raw_data: dict) -> bool:
        """Check if SoilGrids response has at least some non-null property values."""
        try:
            layers = raw_data.get('properties', {}).get('layers', [])
            valid_count = 0
            for layer in layers:
                depths = layer.get('depths', [])
                if depths:
                    mean_val = depths[0].get('values', {}).get('mean')
                    if mean_val is not None:
                        valid_count += 1
            return valid_count >= 2  # At least 2 valid properties
        except Exception:
            return False

    # --------------------------------------------------
    # Source 2: SoilGrids WRB Classification
    # --------------------------------------------------
    def _fetch_soilgrids_classification(self, lat: float, lon: float) -> Optional[dict]:
        """Fetch WRB soil classification from SoilGrids classification endpoint."""
        import requests
        
        url = f"{self.base_url}/classification/query"
        params = {'lat': lat, 'lon': lon, 'number_classes': 5}
        
        try:
            response = requests.get(url, params=params, timeout=30)
            if response.status_code == 200:
                return response.json()
            else:
                logger.warning(f"❌ SoilGrids classification API error: {response.status_code}")
                return None
        except Exception as e:
            logger.warning(f"⚠️ Classification endpoint error: {e}")
            return None

    def _process_wrb_classification(self, wrb_data: dict) -> Optional[dict]:
        """
        Convert WRB classification response to estimated soil properties.
        Uses probability-weighted blending of top WRB classes.
        
        SoilGrids format: wrb_class_probability is a list of [name, prob] pairs,
        e.g. [["Cambisols", 22], ["Regosols", 18], ["Leptosols", 14]]
        """
        try:
            wrb_class = wrb_data.get('wrb_class_name', '')
            probabilities = wrb_data.get('wrb_class_probability', [])
            
            # Try probability-weighted blending first
            if probabilities and len(probabilities) > 0:
                blended = self._blend_wrb_estimates(probabilities)
                if blended:
                    return blended
            
            # Fallback: direct lookup of top class
            if wrb_class and wrb_class in WRB_SOIL_ESTIMATES:
                return WRB_SOIL_ESTIMATES[wrb_class].copy()
            
            # Try partial match (e.g., "Haplic Cambisols" → "Cambisols")
            if wrb_class:
                for key in WRB_SOIL_ESTIMATES:
                    if key.lower() in wrb_class.lower() or wrb_class.lower() in key.lower():
                        return WRB_SOIL_ESTIMATES[key].copy()
            
            return None
        except Exception as e:
            logger.warning(f"⚠️ Error processing WRB classification: {e}")
            return None

    def _blend_wrb_estimates(self, probabilities: list) -> Optional[dict]:
        """
        Blend estimated properties from multiple WRB classes weighted by probability.
        
        Input format from SoilGrids: list of [name, probability] pairs
        e.g. [["Cambisols", 22], ["Regosols", 18], ["Leptosols", 14]]
        """
        total_weight = 0
        blended = {k: 0.0 for k in ['clay', 'sand', 'silt', 'phh2o', 'soc', 'nitrogen', 'bdod']}
        
        for entry in probabilities:
            # Handle both [name, prob] lists and {"name": ..., "probability": ...} dicts
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                name, prob = entry[0], entry[1]
            elif isinstance(entry, dict):
                name = entry.get('name', '')
                prob = entry.get('probability', 0)
            else:
                continue
            
            if not isinstance(prob, (int, float)) or prob <= 0:
                continue
            
            # Find matching WRB class
            estimates = self._lookup_wrb(name)
            
            if estimates:
                for prop in blended:
                    blended[prop] += estimates[prop] * prob
                total_weight += prob
        
        if total_weight <= 0:
            return None
        
        # Normalize
        return {k: round(v / total_weight) for k, v in blended.items()}

    def _lookup_wrb(self, name: str) -> Optional[dict]:
        """Lookup WRB class estimates by exact or partial match."""
        if not name:
            return None
        if name in WRB_SOIL_ESTIMATES:
            return WRB_SOIL_ESTIMATES[name]
        # Partial match
        for key in WRB_SOIL_ESTIMATES:
            if key.lower() in name.lower() or name.lower() in key.lower():
                return WRB_SOIL_ESTIMATES[key]
        return None

    # --------------------------------------------------
    # Source 3: Regional Soil Database
    # --------------------------------------------------
    def _get_regional_estimate(self, lat: float, lon: float) -> Optional[tuple]:
        """
        Find matching region from built-in database.
        Returns (region_name, properties_dict) or None.
        """
        best_match = None
        best_distance = float('inf')
        
        for lat_min, lat_max, lon_min, lon_max, name, props in REGIONAL_SOIL_DB:
            if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
                # Inside region — use center distance for tiebreaking
                center_lat = (lat_min + lat_max) / 2
                center_lon = (lon_min + lon_max) / 2
                dist = math.sqrt((lat - center_lat) ** 2 + (lon - center_lon) ** 2)
                if dist < best_distance:
                    best_distance = dist
                    best_match = (name, props.copy())
        
        return best_match

    # --------------------------------------------------
    # Shared processing
    # --------------------------------------------------
    def _estimates_to_raw_format(self, props: dict) -> dict:
        """Convert an estimates dict (SoilGrids native units) to SoilGrids-like response format."""
        layers = []
        for prop_name in ['clay', 'sand', 'silt', 'phh2o', 'soc', 'nitrogen', 'bdod']:
            if prop_name in props:
                layers.append({
                    'name': prop_name,
                    'depths': [{'values': {'mean': props[prop_name]}}],
                })
        return {'properties': {'layers': layers}}

    def _process_soil_data(self, raw_data: dict, lat: float, lon: float,
                           source: str = 'ISRIC SoilGrids 2.0') -> dict:
        """Process raw SoilGrids response (or synthetic) into a comprehensive report."""
        
        properties = {}
        try:
            layers = raw_data.get('properties', {}).get('layers', [])
            for layer in layers:
                prop_name = layer.get('name', '')
                depths = layer.get('depths', [])
                if depths:
                    values = depths[0].get('values', {})
                    mean_val = values.get('mean')
                    if mean_val is not None:
                        properties[prop_name] = mean_val
        except (KeyError, IndexError) as e:
            logger.warning(f"⚠️ Error parsing SoilGrids response: {e}")
        
        # Convert units
        clay_pct = properties.get('clay', 0) / 10   # g/kg → %
        sand_pct = properties.get('sand', 0) / 10
        silt_pct = properties.get('silt', 0) / 10
        ph_value = properties.get('phh2o', 0) / 10  # pH*10 → pH
        soc_value = properties.get('soc', 0) / 10   # dg/kg → g/kg
        nitrogen = properties.get('nitrogen', 0) / 100  # cg/kg → g/kg
        bulk_density = properties.get('bdod', 0) / 100  # cg/cm³ → g/cm³
        
        # Classify soil texture
        texture = classify_soil_texture(clay_pct, sand_pct, silt_pct)
        
        # Calculate health score
        health = get_soil_health_score(ph_value, soc_value, clay_pct, sand_pct)
        
        # Get crop recommendations
        crops = self._recommend_crops(ph_value, texture, soc_value)
        
        return {
            'location': {'latitude': lat, 'longitude': lon},
            'properties': {
                'clay': {'value': round(clay_pct, 1), 'unit': '%'},
                'sand': {'value': round(sand_pct, 1), 'unit': '%'},
                'silt': {'value': round(silt_pct, 1), 'unit': '%'},
                'ph': {'value': round(ph_value, 1), 'unit': 'pH'},
                'organic_carbon': {'value': round(soc_value, 1), 'unit': 'g/kg'},
                'nitrogen': {'value': round(nitrogen, 2), 'unit': 'g/kg'},
                'bulk_density': {'value': round(bulk_density, 2), 'unit': 'g/cm³'},
            },
            'classification': {
                'texture': texture,
                'health_score': health,
            },
            'recommendations': {
                'suitable_crops': crops,
                'fertilizer_advice': self._get_fertilizer_advice(ph_value, soc_value, nitrogen),
            },
            'source': source,
            'depth': '0-5cm',
        }
    
    def _recommend_crops(self, ph: float, texture: str, soc: float) -> list:
        """Recommend suitable crops based on soil properties."""
        crops = []
        
        if 5.5 <= ph <= 7.0:
            crops.extend(['Rice', 'Corn', 'Wheat', 'Potato', 'Tomato', 'Soybean'])
        elif 7.0 < ph <= 8.0:
            crops.extend(['Wheat', 'Barley', 'Cotton', 'Sunflower', 'Chickpea'])
        elif 4.5 <= ph < 5.5:
            crops.extend(['Tea', 'Blueberry', 'Potato', 'Rice'])
        elif ph > 8.0:
            crops.extend(['Date Palm', 'Barley', 'Sugar Beet'])
        
        if 'Sandy' in texture:
            crops = [c for c in crops if c not in ['Rice']]
            crops.extend(['Groundnut', 'Carrot', 'Watermelon'])
        elif 'Clay' in texture:
            crops.extend(['Rice', 'Sugarcane'])
            crops = [c for c in crops if c not in ['Carrot', 'Groundnut']]
        
        seen = set()
        unique_crops = []
        for crop in crops:
            if crop not in seen:
                seen.add(crop)
                unique_crops.append(crop)
        
        return unique_crops[:8]
    
    def _get_fertilizer_advice(self, ph: float, soc: float, nitrogen: float) -> list:
        """Generate fertilizer recommendations based on soil analysis."""
        advice = []
        
        if ph < 5.5:
            advice.append({
                'issue': 'Acidic soil',
                'action': 'Apply agricultural lime (CaCO₃) at 2-4 tons/hectare',
                'priority': 'high'
            })
        elif ph > 8.0:
            advice.append({
                'issue': 'Alkaline soil',
                'action': 'Apply elemental sulfur or gypsum. Add organic matter.',
                'priority': 'high'
            })
        
        if soc < 10:
            advice.append({
                'issue': 'Low organic carbon',
                'action': 'Add compost, farmyard manure, or green manure crops',
                'priority': 'high'
            })
        elif soc < 20:
            advice.append({
                'issue': 'Moderate organic carbon',
                'action': 'Maintain with crop residue incorporation and mulching',
                'priority': 'medium'
            })
        
        if nitrogen < 0.5:
            advice.append({
                'issue': 'Low nitrogen',
                'action': 'Apply urea (46-0-0) at 100-150 kg/hectare or grow legume cover crops',
                'priority': 'high'
            })
        
        if not advice:
            advice.append({
                'issue': 'Soil in good condition',
                'action': 'Maintain current practices. Apply balanced NPK (10-10-10) as maintenance.',
                'priority': 'low'
            })
        
        return advice
    
    def _get_fallback_data(self, lat: float, lon: float) -> dict:
        """Provide estimated data when all sources fail. Delegates to regional or global."""
        regional = self._get_regional_estimate(lat, lon)
        if regional:
            region_name, props = regional
            fake_raw = self._estimates_to_raw_format(props)
            return self._process_soil_data(
                fake_raw, lat, lon,
                source=f'Regional Estimate ({region_name})'
            )
        # Global fallback
        fake_raw = self._estimates_to_raw_format(GLOBAL_AVERAGE_SOIL)
        result = self._process_soil_data(
            fake_raw, lat, lon,
            source='Global Average (no specific data available)'
        )
        result['note'] = 'No region-specific data available. Conduct a local soil test for accurate results.'
        return result
    
    def get_soil_summary(self, lat: float, lon: float) -> str:
        """Get a human-readable soil summary for farmers."""
        data = self.get_soil_data(lat, lon)
        
        props = data.get('properties', {})
        classification = data.get('classification', {})
        recs = data.get('recommendations', {})
        
        summary = []
        summary.append(f"📍 Location: ({lat}, {lon})")
        summary.append(f"🏷️ Soil Type: {classification.get('texture', 'Unknown')}")
        
        health = classification.get('health_score') or {}
        if health:
            summary.append(f"💪 Health Score: {health.get('overall_score', 'N/A')}/100 ({health.get('rating', 'N/A')})")
        
        if props:
            summary.append("\n📊 Properties:")
            for key, val in props.items():
                summary.append(f"   {key}: {val.get('value', 'N/A')} {val.get('unit', '')}")
        
        crops = recs.get('suitable_crops', [])
        if crops:
            summary.append(f"\n🌾 Recommended Crops: {', '.join(crops)}")
        
        return '\n'.join(summary)


# ============================================
# MAIN EXECUTION
# ============================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="AgriVision Geo-Spatial Engine")
    parser.add_argument('--lat', type=float, required=True, help='Latitude')
    parser.add_argument('--lon', type=float, required=True, help='Longitude')
    parser.add_argument('--json', action='store_true', help='Output as JSON')
    args = parser.parse_args()
    
    print("🌍 AgriVision Soil Intelligence Engine")
    print("=" * 50)
    
    engine = GeoEngine()
    
    if args.json:
        data = engine.get_soil_data(args.lat, args.lon)
        print(json.dumps(data, indent=2))
    else:
        summary = engine.get_soil_summary(args.lat, args.lon)
        print(summary)

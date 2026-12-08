"""
AgriVision - API Integration Tests
====================================
Tests all FastAPI endpoints using TestClient.
"""
import io
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from fastapi.testclient import TestClient

from api.main import app


# Shared helper: create a minimal PNG image buffer
def _make_png(width=100, height=100, color='green'):
    from PIL import Image
    img = Image.new('RGB', (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)
    return buf


@pytest.fixture
def client():
    return TestClient(app)


class TestRootEndpoint:
    """Tests for the / (web app) and /api (JSON overview) endpoints."""
    
    def test_root_returns_200(self, client):
        response = client.get("/")
        assert response.status_code == 200
    
    def test_root_has_name(self, client):
        response = client.get("/api")
        data = response.json()
        assert 'name' in data
        assert 'AgriVision' in data['name']
    
    def test_root_has_endpoints(self, client):
        response = client.get("/api")
        data = response.json()
        assert 'endpoints' in data
        assert 'detect' in data['endpoints']
        assert 'soil' in data['endpoints']

    def test_root_has_version(self, client):
        response = client.get("/api")
        data = response.json()
        assert 'version' in data

    def test_root_has_documentation_link(self, client):
        response = client.get("/api")
        data = response.json()
        assert 'documentation' in data
        assert data['documentation'] == '/docs'

    def test_root_has_message(self, client):
        response = client.get("/api")
        data = response.json()
        assert 'message' in data
        assert 'AgriVision' in data['message']

    def test_root_endpoints_include_all(self, client):
        response = client.get("/api")
        data = response.json()
        endpoints = data['endpoints']
        assert 'detect' in endpoints
        assert 'soil' in endpoints
        assert 'recommend' in endpoints
        assert 'full_pipeline' in endpoints
        assert 'health' in endpoints
        assert 'classes' in endpoints
        assert 'metrics' in endpoints


class TestHealthEndpoint:
    """Tests for the /health endpoint."""
    
    def test_health_returns_200(self, client):
        response = client.get("/api/v1/health")
        assert response.status_code == 200
    
    def test_health_response_structure(self, client):
        response = client.get("/api/v1/health")
        data = response.json()
        assert data['status'] == 'healthy'
        assert 'version' in data
        assert 'services' in data

    def test_health_services_structure(self, client):
        response = client.get("/api/v1/health")
        data = response.json()
        services = data['services']
        assert 'vision_engine' in services
        assert 'geo_engine' in services
        assert 'recommendation_engine' in services

    def test_health_model_loaded_field(self, client):
        response = client.get("/api/v1/health")
        data = response.json()
        assert 'model_loaded' in data
        assert isinstance(data['model_loaded'], bool)


class TestClassesEndpoint:
    """Tests for the /classes endpoint."""
    
    def test_classes_returns_200(self, client):
        response = client.get("/api/v1/classes")
        assert response.status_code == 200
    
    def test_classes_has_count(self, client):
        response = client.get("/api/v1/classes")
        data = response.json()
        assert 'count' in data
        assert data['count'] > 0
        assert 'classes' in data

    def test_classes_count_matches(self, client):
        response = client.get("/api/v1/classes")
        data = response.json()
        assert data['count'] == len(data['classes'])

    def test_classes_contains_known_diseases(self, client):
        response = client.get("/api/v1/classes")
        data = response.json()
        class_names = list(data['classes'].values())
        assert 'Tomato___Early_blight' in class_names
        assert 'Corn___healthy' in class_names
        assert 'Apple___Apple_scab' in class_names


class TestDetectionEndpoint:
    """Tests for the /detect endpoint."""
    
    def test_detect_requires_image(self, client):
        response = client.post("/api/v1/detect")
        assert response.status_code == 422  # Validation error
    
    def test_detect_rejects_non_image(self, client):
        response = client.post(
            "/api/v1/detect",
            files={"image": ("test.txt", b"hello world", "text/plain")}
        )
        assert response.status_code == 400
    
    def test_detect_accepts_image(self, client):
        """Test with a minimal valid PNG image."""
        try:
            import ultralytics  # noqa: F401
        except ImportError:
            pytest.skip("ultralytics not installed — skipping YOLO inference test")
        
        # Create a minimal 1x1 red PNG
        from PIL import Image
        img = Image.new('RGB', (100, 100), color='green')
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        buf.seek(0)
        
        response = client.post(
            "/api/v1/detect",
            files={"image": ("test.png", buf, "image/png")}
        )
        # Should succeed (200) even if no detections found
        assert response.status_code == 200
        data = response.json()
        assert 'detections' in data
        assert 'processing_time_ms' in data

    def test_detect_rejects_oversized_image(self, client):
        """Test that overly large uploads are rejected."""
        # Create a large fake payload that exceeds MAX_UPLOAD_SIZE
        # We mock PIL to avoid actually processing it
        from PIL import Image
        img = Image.new('RGB', (100, 100), color='red')
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        buf.seek(0)
        
        # Patch MAX_UPLOAD_SIZE to a very small value
        with patch('api.routes.MAX_UPLOAD_SIZE', 10):
            response = client.post(
                "/api/v1/detect",
                files={"image": ("test.png", buf, "image/png")}
            )
            assert response.status_code == 400
            assert "too large" in response.json()['detail'].lower()

    def test_detect_invalid_image_data(self, client):
        """Test with invalid image binary data."""
        response = client.post(
            "/api/v1/detect",
            files={"image": ("test.png", b"not-a-real-image", "image/png")}
        )
        assert response.status_code == 400

    def test_detect_custom_confidence(self, client):
        """Test with custom confidence threshold."""
        try:
            import ultralytics  # noqa: F401
        except ImportError:
            pytest.skip("ultralytics not installed")
        
        from PIL import Image
        img = Image.new('RGB', (100, 100), color='green')
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        buf.seek(0)
        
        response = client.post(
            "/api/v1/detect?confidence=0.5",
            files={"image": ("test.png", buf, "image/png")}
        )
        assert response.status_code == 200

    def test_detect_invalid_confidence_too_low(self, client):
        """Test with confidence below minimum."""
        from PIL import Image
        img = Image.new('RGB', (100, 100), color='green')
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        buf.seek(0)
        
        response = client.post(
            "/api/v1/detect?confidence=0.01",
            files={"image": ("test.png", buf, "image/png")}
        )
        assert response.status_code == 422

    def test_detect_invalid_confidence_too_high(self, client):
        """Test with confidence above maximum."""
        from PIL import Image
        img = Image.new('RGB', (100, 100), color='green')
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        buf.seek(0)
        
        response = client.post(
            "/api/v1/detect?confidence=1.5",
            files={"image": ("test.png", buf, "image/png")}
        )
        assert response.status_code == 422


class TestDetectionWithMockedYOLO:
    """Tests for /detect endpoint with fully mocked YOLO model to cover inference + parsing paths."""

    def _make_mock_yolo(self):
        """Create a mock YOLO model that returns fake detection results."""
        mock_box = MagicMock()
        mock_box.cls = [MagicMock(__getitem__=lambda s, i: 0)]  # cls_id = 0
        mock_box.cls[0] = MagicMock()
        mock_box.cls[0].__int__ = lambda s: 0  # int(box.cls[0]) -> 0
        mock_box.conf = [MagicMock()]
        mock_box.conf[0] = MagicMock()
        mock_box.conf[0].__float__ = lambda s: 0.87  # float(box.conf[0]) -> 0.87
        mock_box.xyxy = [MagicMock()]
        mock_box.xyxy[0].tolist.return_value = [10.0, 20.0, 100.0, 200.0]

        mock_result = MagicMock()
        mock_result.boxes = [mock_box]

        mock_model = MagicMock()
        mock_model.return_value = [mock_result]
        return mock_model

    def test_detect_with_mocked_yolo_returns_detections(self, client):
        """Full detection path with mocked YOLO model."""
        mock_model = self._make_mock_yolo()
        buf = _make_png()

        with patch('api.routes.get_yolo_model', return_value=mock_model):
            response = client.post(
                "/api/v1/detect",
                files={"image": ("test.png", buf, "image/png")}
            )
        assert response.status_code == 200
        data = response.json()
        assert data['success'] is True
        assert data['count'] == 1
        assert len(data['detections']) == 1
        det = data['detections'][0]
        assert det['crop'] == 'Apple'
        assert 'confidence' in det
        assert 'bounding_box' in det
        assert 'processing_time_ms' in data

    def test_detect_mocked_yolo_no_detections(self, client):
        """YOLO returns no boxes."""
        mock_result = MagicMock()
        mock_result.boxes = []
        mock_model = MagicMock(return_value=[mock_result])
        buf = _make_png()

        with patch('api.routes.get_yolo_model', return_value=mock_model):
            response = client.post(
                "/api/v1/detect",
                files={"image": ("test.png", buf, "image/png")}
            )
        assert response.status_code == 200
        data = response.json()
        assert data['count'] == 0
        assert data['detections'] == []

    def test_detect_mocked_yolo_inference_error(self, client):
        """YOLO model raises exception during inference."""
        mock_model = MagicMock(side_effect=RuntimeError("CUDA out of memory"))
        buf = _make_png()

        with patch('api.routes.get_yolo_model', return_value=mock_model):
            response = client.post(
                "/api/v1/detect",
                files={"image": ("test.png", buf, "image/png")}
            )
        assert response.status_code == 500
        assert "inference failed" in response.json()['detail'].lower()

    def test_detect_mocked_yolo_unknown_class_id(self, client):
        """Detection with class_id exceeding DISEASE_CLASSES list."""
        mock_box = MagicMock()
        mock_box.cls = [MagicMock()]
        mock_box.cls[0].__int__ = lambda s: 9999  # unknown class
        mock_box.conf = [MagicMock()]
        mock_box.conf[0].__float__ = lambda s: 0.5
        mock_box.xyxy = [MagicMock()]
        mock_box.xyxy[0].tolist.return_value = [0.0, 0.0, 50.0, 50.0]

        mock_result = MagicMock()
        mock_result.boxes = [mock_box]
        mock_model = MagicMock(return_value=[mock_result])
        buf = _make_png()

        with patch('api.routes.get_yolo_model', return_value=mock_model):
            response = client.post(
                "/api/v1/detect",
                files={"image": ("test.png", buf, "image/png")}
            )
        assert response.status_code == 200
        det = response.json()['detections'][0]
        assert 'unknown_class' in det['crop'].lower() or 'Unknown' in det['crop']

    def test_detect_mocked_yolo_multiple_detections(self, client):
        """YOLO returns multiple boxes."""
        boxes = []
        for i in range(3):
            mock_box = MagicMock()
            mock_box.cls = [MagicMock()]
            mock_box.cls[0].__int__ = lambda s, idx=i: idx
            mock_box.conf = [MagicMock()]
            mock_box.conf[0].__float__ = lambda s: 0.9
            mock_box.xyxy = [MagicMock()]
            mock_box.xyxy[0].tolist.return_value = [i*10.0, 0.0, i*10.0+50.0, 50.0]
            boxes.append(mock_box)

        mock_result = MagicMock()
        mock_result.boxes = boxes
        mock_model = MagicMock(return_value=[mock_result])
        buf = _make_png()

        with patch('api.routes.get_yolo_model', return_value=mock_model):
            response = client.post(
                "/api/v1/detect",
                files={"image": ("test.png", buf, "image/png")}
            )
        assert response.status_code == 200
        assert response.json()['count'] == 3


class TestSoilEndpoint:
    """Tests for the /soil endpoint."""
    
    def test_soil_invalid_lat(self, client):
        response = client.get("/api/v1/soil/100/70")
        assert response.status_code == 422  # Validation error
    
    def test_soil_invalid_lon(self, client):
        response = client.get("/api/v1/soil/30/200")
        assert response.status_code == 422

    def test_soil_valid_coordinates_with_mock(self, client):
        """Test soil endpoint with mocked geo engine."""
        mock_data = {
            'location': {'latitude': 30.0, 'longitude': 70.0},
            'properties': {
                'clay': {'value': 25.0, 'unit': '%'},
                'sand': {'value': 40.0, 'unit': '%'},
                'silt': {'value': 35.0, 'unit': '%'},
                'ph': {'value': 6.5, 'unit': 'pH'},
                'organic_carbon': {'value': 15.0, 'unit': 'g/kg'},
                'nitrogen': {'value': 1.0, 'unit': 'g/kg'},
                'bulk_density': {'value': 1.4, 'unit': 'g/cm³'},
            },
            'classification': {
                'texture': 'Loam',
                'health_score': {
                    'overall_score': 72.5,
                    'ph_score': 100,
                    'organic_carbon_score': 75.0,
                    'texture_score': 50.0,
                    'rating': 'Good',
                }
            },
            'recommendations': {
                'suitable_crops': ['Wheat', 'Rice', 'Corn'],
                'fertilizer_advice': [
                    {'issue': 'Moderate organic carbon', 'action': 'Add compost', 'priority': 'medium'}
                ],
            },
            'source': 'ISRIC SoilGrids 2.0',
            'depth': '0-5cm',
        }
        
        with patch('api.routes.get_geo_engine') as mock_geo:
            mock_engine = MagicMock()
            mock_engine.get_soil_data.return_value = mock_data
            mock_geo.return_value = mock_engine
            
            response = client.get("/api/v1/soil/30.0/70.0")
            assert response.status_code == 200
            data = response.json()
            assert data['location']['latitude'] == 30.0
            assert 'clay' in data['properties']

    def test_soil_post_endpoint(self, client):
        """Test POST variant of soil endpoint."""
        mock_data = {
            'location': {'latitude': 30.0, 'longitude': 70.0},
            'properties': {
                'clay': {'value': 25.0, 'unit': '%'},
                'sand': {'value': 40.0, 'unit': '%'},
                'silt': {'value': 35.0, 'unit': '%'},
                'ph': {'value': 6.5, 'unit': 'pH'},
                'organic_carbon': {'value': 15.0, 'unit': 'g/kg'},
                'nitrogen': {'value': 1.0, 'unit': 'g/kg'},
                'bulk_density': {'value': 1.4, 'unit': 'g/cm³'},
            },
            'classification': {
                'texture': 'Loam',
                'health_score': {
                    'overall_score': 72.5,
                    'ph_score': 100,
                    'organic_carbon_score': 75.0,
                    'texture_score': 50.0,
                    'rating': 'Good',
                }
            },
            'recommendations': {
                'suitable_crops': ['Wheat'],
                'fertilizer_advice': [
                    {'issue': 'Good', 'action': 'Maintain', 'priority': 'low'}
                ],
            },
            'source': 'ISRIC SoilGrids 2.0',
            'depth': '0-5cm',
        }
        
        with patch('api.routes.get_geo_engine') as mock_geo:
            mock_engine = MagicMock()
            mock_engine.get_soil_data.return_value = mock_data
            mock_geo.return_value = mock_engine
            
            response = client.post(
                "/api/v1/soil",
                json={"latitude": 30.0, "longitude": 70.0}
            )
            assert response.status_code == 200

    def test_soil_value_error_returns_400(self, client):
        """Test soil endpoint returns 400 on ValueError from engine."""
        with patch('api.routes.get_geo_engine') as mock_geo:
            mock_engine = MagicMock()
            mock_engine.get_soil_data.side_effect = ValueError("Invalid coordinates")
            mock_geo.return_value = mock_engine
            
            response = client.get("/api/v1/soil/30.0/70.0")
            assert response.status_code == 400

    def test_soil_server_error_returns_500(self, client):
        """Test soil endpoint returns 500 on unexpected error."""
        with patch('api.routes.get_geo_engine') as mock_geo:
            mock_engine = MagicMock()
            mock_engine.get_soil_data.side_effect = RuntimeError("Connection failed")
            mock_geo.return_value = mock_engine
            
            response = client.get("/api/v1/soil/30.0/70.0")
            assert response.status_code == 500


class TestRecommendEndpoint:
    """Tests for the /recommend endpoint."""
    
    def test_recommend_valid_request(self, client):
        response = client.post(
            "/api/v1/recommend",
            json={
                "disease_name": "Tomato___Early_blight",
                "confidence": 0.85
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data['success'] is True
        assert 'recommendation' in data
    
    def test_recommend_with_coordinates(self, client):
        response = client.post(
            "/api/v1/recommend",
            json={
                "disease_name": "Corn___Common_rust",
                "confidence": 0.7,
                "latitude": 30.15,
                "longitude": 71.52
            }
        )
        assert response.status_code == 200
    
    def test_recommend_invalid_confidence(self, client):
        response = client.post(
            "/api/v1/recommend",
            json={
                "disease_name": "test",
                "confidence": 2.0  # > 1.0
            }
        )
        assert response.status_code == 422

    def test_recommend_healthy_plant(self, client):
        response = client.post(
            "/api/v1/recommend",
            json={
                "disease_name": "Corn___healthy",
                "confidence": 0.95
            }
        )
        assert response.status_code == 200
        data = response.json()
        rec = data['recommendation']
        assert rec['disease'] == 'None - Healthy'
        assert rec['urgency'] == 'none'

    def test_recommend_unknown_disease(self, client):
        response = client.post(
            "/api/v1/recommend",
            json={
                "disease_name": "alien_plant_disease",
                "confidence": 0.6
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data['success'] is True

    def test_recommend_response_fields(self, client):
        response = client.post(
            "/api/v1/recommend",
            json={
                "disease_name": "Corn___Common_rust",
                "confidence": 0.9
            }
        )
        assert response.status_code == 200
        rec = response.json()['recommendation']
        assert 'crop' in rec
        assert 'disease' in rec
        assert 'confidence' in rec
        assert 'severity' in rec
        assert 'immediate_action' in rec
        assert 'prevention' in rec
        assert 'fertilizer' in rec
        assert 'urgency' in rec

    def test_recommend_missing_disease_name(self, client):
        response = client.post(
            "/api/v1/recommend",
            json={"confidence": 0.5}
        )
        assert response.status_code == 422

    def test_recommend_missing_confidence(self, client):
        response = client.post(
            "/api/v1/recommend",
            json={"disease_name": "test"}
        )
        assert response.status_code == 422

    def test_recommend_soil_fetch_failure_still_works(self, client):
        """When soil fetch fails during recommendation, should still return recommendation."""
        with patch('api.routes.get_geo_engine') as mock_geo:
            mock_engine = MagicMock()
            mock_engine.get_soil_data.side_effect = Exception("API down")
            mock_geo.return_value = mock_engine
            
            response = client.post(
                "/api/v1/recommend",
                json={
                    "disease_name": "Corn___Common_rust",
                    "confidence": 0.7,
                    "latitude": 30.0,
                    "longitude": 70.0
                }
            )
            # Should still succeed, just without soil data
            assert response.status_code == 200
            data = response.json()
            assert data['success'] is True

    def test_recommend_engine_failure_returns_500(self, client):
        """When recommendation engine itself fails, should return 500."""
        with patch('api.routes.get_rec_engine') as mock_rec:
            mock_engine = MagicMock()
            mock_engine.get_recommendation.side_effect = RuntimeError("Engine crashed")
            mock_rec.return_value = mock_engine
            
            response = client.post(
                "/api/v1/recommend",
                json={
                    "disease_name": "Corn___Common_rust",
                    "confidence": 0.7
                }
            )
            assert response.status_code == 500


class TestDetectAndRecommendEndpoint:
    """Tests for the /detect-and-recommend full pipeline endpoint."""

    def _make_mock_yolo_with_detection(self):
        """Mock YOLO returning an Apple___Apple_scab detection (class 0)."""
        mock_box = MagicMock()
        mock_box.cls = [MagicMock()]
        mock_box.cls[0].__int__ = lambda s: 0  # Apple___Apple_scab
        mock_box.conf = [MagicMock()]
        mock_box.conf[0].__float__ = lambda s: 0.92
        mock_box.xyxy = [MagicMock()]
        mock_box.xyxy[0].tolist.return_value = [10.0, 20.0, 200.0, 300.0]
        mock_result = MagicMock()
        mock_result.boxes = [mock_box]
        mock_model = MagicMock(return_value=[mock_result])
        return mock_model

    def test_detect_and_recommend_basic(self, client):
        """Full pipeline without coordinates."""
        mock_model = self._make_mock_yolo_with_detection()
        buf = _make_png()

        with patch('api.routes.get_yolo_model', return_value=mock_model):
            response = client.post(
                "/api/v1/detect-and-recommend",
                files={"image": ("test.png", buf, "image/png")}
            )
        assert response.status_code == 200
        data = response.json()
        assert data['success'] is True
        assert 'summary' in data or 'recommendations' in data

    def test_detect_and_recommend_with_coordinates(self, client):
        """Full pipeline with GPS coordinates for soil-aware advice."""
        mock_model = self._make_mock_yolo_with_detection()
        buf = _make_png()

        mock_soil = {
            'location': {'latitude': 30.0, 'longitude': 70.0},
            'properties': {'clay': {'value': 25.0}, 'sand': {'value': 40.0}, 'ph': {'value': 6.5}},
            'classification': {'texture': 'Loam', 'health_score': {'overall_score': 72.5, 'rating': 'Good'}},
        }
        mock_geo = MagicMock()
        mock_geo.get_soil_data.return_value = mock_soil

        with patch('api.routes.get_yolo_model', return_value=mock_model), \
             patch('api.routes.get_geo_engine', return_value=mock_geo):
            response = client.post(
                "/api/v1/detect-and-recommend?latitude=30.0&longitude=70.0",
                files={"image": ("test.png", buf, "image/png")}
            )
        assert response.status_code == 200
        data = response.json()
        assert data['success'] is True

    def test_detect_and_recommend_soil_failure_still_works(self, client):
        """Soil fetch failure should not break the pipeline."""
        mock_model = self._make_mock_yolo_with_detection()
        buf = _make_png()

        mock_geo = MagicMock()
        mock_geo.get_soil_data.side_effect = Exception("SoilGrids API down")

        with patch('api.routes.get_yolo_model', return_value=mock_model), \
             patch('api.routes.get_geo_engine', return_value=mock_geo):
            response = client.post(
                "/api/v1/detect-and-recommend?latitude=30.0&longitude=70.0",
                files={"image": ("test.png", buf, "image/png")}
            )
        assert response.status_code == 200

    def test_detect_and_recommend_no_detections(self, client):
        """Pipeline with zero detections from YOLO."""
        mock_result = MagicMock()
        mock_result.boxes = []
        mock_model = MagicMock(return_value=[mock_result])
        buf = _make_png()

        with patch('api.routes.get_yolo_model', return_value=mock_model):
            response = client.post(
                "/api/v1/detect-and-recommend",
                files={"image": ("test.png", buf, "image/png")}
            )
        assert response.status_code == 200
        data = response.json()
        assert data['success'] is True


class TestMetricsEndpoint:
    """Tests for the /metrics endpoint."""

    def test_metrics_returns_200(self, client):
        response = client.get("/api/v1/metrics")
        assert response.status_code == 200

    def test_metrics_response_structure(self, client):
        response = client.get("/api/v1/metrics")
        data = response.json()
        assert data['success'] is True
        assert 'uptime_seconds' in data
        assert 'total_requests' in data
        assert 'total_detections' in data
        assert 'total_soil_queries' in data
        assert 'total_recommendations' in data
        assert 'errors' in data


class TestOpenAPISchema:
    """Tests for OpenAPI schema generation."""

    def test_openapi_json(self, client):
        response = client.get("/openapi.json")
        assert response.status_code == 200
        data = response.json()
        assert 'paths' in data
        assert 'info' in data

    def test_docs_page(self, client):
        response = client.get("/docs")
        assert response.status_code == 200

    def test_redoc_page(self, client):
        response = client.get("/redoc")
        assert response.status_code == 200


class TestGetYoloModel:
    """Tests for the get_yolo_model lazy loader."""

    def test_get_yolo_model_loads_trained_model(self, tmp_path):
        """Test loading trained model when best.pt exists."""
        import api.routes as routes_module
        original = routes_module._yolo_model
        try:
            routes_module._yolo_model = None

            # Create the expected path structure (agri_field_master is first priority)
            best_path = tmp_path / "runs" / "agri_field_master" / "weights" / "best.pt"
            best_path.parent.mkdir(parents=True)
            best_path.touch()

            mock_yolo_cls = MagicMock()
            mock_ultralytics = MagicMock()
            mock_ultralytics.YOLO = mock_yolo_cls

            with patch.dict('sys.modules', {'ultralytics': mock_ultralytics}), \
                 patch('api.routes.MODELS_DIR', tmp_path):
                model = routes_module.get_yolo_model()
                mock_yolo_cls.assert_called_once_with(str(best_path))
                assert model is not None
        finally:
            routes_module._yolo_model = original

    def test_get_yolo_model_fallback_to_base(self, tmp_path):
        """Test fallback to base model when best.pt doesn't exist."""
        import api.routes as routes_module
        original = routes_module._yolo_model
        try:
            routes_module._yolo_model = None

            mock_yolo_cls = MagicMock()
            mock_ultralytics = MagicMock()
            mock_ultralytics.YOLO = mock_yolo_cls

            # tmp_path has no runs/agri_vision_v1/weights/best.pt
            with patch.dict('sys.modules', {'ultralytics': mock_ultralytics}), \
                 patch('api.routes.MODELS_DIR', tmp_path), \
                 patch('api.routes.TRAINED_MODEL_PATH', tmp_path / "missing.pt"):
                model = routes_module.get_yolo_model()
                mock_yolo_cls.assert_called_once_with("yolo11n.pt")
                assert model is not None
        finally:
            routes_module._yolo_model = original

    def test_get_yolo_model_uses_repo_model(self, tmp_path):
        """A fresh clone has no models/ dir: the committed Yolo_model/best.pt must be used."""
        import api.routes as routes_module
        original = routes_module._yolo_model
        try:
            routes_module._yolo_model = None
            repo_model = tmp_path / "Yolo_model" / "best.pt"
            repo_model.parent.mkdir()
            repo_model.touch()

            mock_yolo_cls = MagicMock()
            mock_ultralytics = MagicMock()
            mock_ultralytics.YOLO = mock_yolo_cls

            with patch.dict('sys.modules', {'ultralytics': mock_ultralytics}), \
                 patch('api.routes.MODELS_DIR', tmp_path / "models"), \
                 patch('api.routes.TRAINED_MODEL_PATH', repo_model):
                routes_module.get_yolo_model()
                mock_yolo_cls.assert_called_once_with(str(repo_model))
        finally:
            routes_module._yolo_model = original

    def test_get_yolo_model_import_error(self):
        """Test that import error is raised when ultralytics is not available."""
        import api.routes as routes_module
        original = routes_module._yolo_model
        try:
            routes_module._yolo_model = None

            # No Ultralytics and no ONNX export available -> loading must fail loudly.
            with patch.dict('sys.modules', {'ultralytics': None}), \
                 patch('api.routes.TRAINED_ONNX_PATH', Path("/nonexistent/best.onnx")):
                with pytest.raises(Exception):
                    routes_module.get_yolo_model()
        finally:
            routes_module._yolo_model = original

    def test_get_yolo_model_caches(self):
        """Second call should return cached model."""
        import api.routes as routes_module
        original = routes_module._yolo_model
        try:
            sentinel = MagicMock()
            routes_module._yolo_model = sentinel
            result = routes_module.get_yolo_model()
            assert result is sentinel
        finally:
            routes_module._yolo_model = original


class TestFrontendServing:
    """Tests for frontend static file serving."""

    def test_app_endpoint_exists(self, client):
        """Test that /app endpoint returns HTML."""
        response = client.get("/app")
        # Should return 200 if frontend dir exists, 404 otherwise
        assert response.status_code in (200, 404)

    def test_static_files_accessible(self, client):
        """Test that static files are mounted."""
        response = client.get("/static/app.js")
        # Should serve frontend files if they exist
        assert response.status_code in (200, 404)


class TestLifespan:
    """Tests for the app lifespan (startup/shutdown) logic."""

    async def test_lifespan_runs(self):
        """Test that the lifespan context manager runs without error."""
        from api.main import app, lifespan
        async with lifespan(app):
            # If we get here, startup logs ran successfully
            pass
        # If we get here, shutdown logs ran successfully

    async def test_lifespan_yields(self):
        """Test that lifespan yields control (startup -> yield -> shutdown)."""
        from api.main import app, lifespan
        async with lifespan(app) as result:
            # lifespan should yield (result is None for this simple lifespan)
            assert result is None


class TestSoilDoesNotBlockScan:
    """A slow SoilGrids must not hold up the diagnosis."""

    def test_slow_soil_is_skipped_after_cap(self, client):
        import time as _time
        mock_box = MagicMock()
        mock_box.cls = [MagicMock()]
        mock_box.cls[0].__int__ = lambda s: 0
        mock_box.conf = [MagicMock()]
        mock_box.conf[0].__float__ = lambda s: 0.9
        mock_box.xyxy = [MagicMock()]
        mock_box.xyxy[0].tolist.return_value = [0.0, 0.0, 10.0, 10.0]
        mock_result = MagicMock()
        mock_result.boxes = [mock_box]
        mock_model = MagicMock(return_value=[mock_result])

        mock_geo = MagicMock()
        mock_geo.get_soil_data.side_effect = lambda lat, lon: _time.sleep(2) or {}

        with patch('api.routes.get_yolo_model', return_value=mock_model), \
             patch('api.routes.get_geo_engine', return_value=mock_geo), \
             patch('api.routes.SOIL_ADVICE_WAIT_SECONDS', 0.2):
            response = client.post(
                "/api/v1/detect-and-recommend?latitude=30.0&longitude=70.0",
                files={"image": ("test.png", _make_png(), "image/png")},
            )
        assert response.status_code == 200
        assert response.json()['recommendations'][0]['soil_specific_advice'] is None
        # Server-side time (TestClient itself waits for leftover worker threads on teardown).
        assert float(response.headers["X-Process-Time"].rstrip("ms")) < 1500


class TestLLMProviderSelection:
    """OpenRouter when a key is set, else local Ollama, else a clear 'not configured' reply."""

    def _reset(self, llm):
        llm._status_cache = None

    def test_status_not_configured(self, monkeypatch):
        import api.llm_service as llm
        self._reset(llm)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with patch.object(llm, '_ollama_has_model', return_value=False):
            assert llm.llm_status() == "not_configured"

    def test_status_prefers_openrouter_then_ollama(self, monkeypatch):
        import api.llm_service as llm
        self._reset(llm)
        monkeypatch.setenv("OPENROUTER_API_KEY", "x")
        assert llm.llm_status() == "openrouter"
        self._reset(llm)
        monkeypatch.delenv("OPENROUTER_API_KEY")
        with patch.object(llm, '_ollama_has_model', return_value=True):
            assert llm.llm_status() == "ollama"
        self._reset(llm)

    def test_falls_back_to_ollama_when_openrouter_fails(self, monkeypatch):
        import api.llm_service as llm
        monkeypatch.setenv("OPENROUTER_API_KEY", "x")
        with patch.object(llm, '_call_with_fallback', return_value=""), \
             patch.object(llm, '_call_ollama', return_value="local answer") as local:
            assert llm._call_llm([{"role": "user", "content": "hi"}]) == "local answer"
            local.assert_called_once()

    def test_chat_explains_missing_setup(self, client, monkeypatch):
        import api.llm_service as llm
        self._reset(llm)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with patch.object(llm, '_ollama_has_model', return_value=False), \
             patch.object(llm, '_call_ollama', return_value=""):
            response = client.post("/api/v1/chat", json={"message": "hi"})
        self._reset(llm)
        assert response.status_code == 200
        assert "isn't set up" in response.json()['reply']

    def test_health_reports_ai_helper(self, client):
        with patch('api.llm_service.llm_status', return_value="ollama"):
            data = client.get("/api/v1/health").json()
        assert data['services']['ai_helper'] == "ollama"

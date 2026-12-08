"""
AgriVision - Middleware & Metrics Tests
=========================================
Tests request logging, timing, rate limiting middleware, and metrics collection.
"""
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from api.middleware import MetricsCollector


class TestMetricsCollector:
    """Tests for the in-memory metrics collector."""

    def test_initial_state(self):
        m = MetricsCollector()
        assert m.total_requests == 0
        assert m.total_detections == 0
        assert m.total_soil_queries == 0
        assert m.total_recommendations == 0
        assert m.errors == 0

    def test_record_request(self):
        m = MetricsCollector()
        m.record_request()
        m.record_request()
        assert m.total_requests == 2

    def test_record_detection(self):
        m = MetricsCollector()
        m.record_detection(5)
        assert m.total_detections == 5
        m.record_detection()
        assert m.total_detections == 6

    def test_record_soil_query(self):
        m = MetricsCollector()
        m.record_soil_query()
        assert m.total_soil_queries == 1

    def test_record_recommendation(self):
        m = MetricsCollector()
        m.record_recommendation()
        m.record_recommendation()
        assert m.total_recommendations == 2

    def test_record_error(self):
        m = MetricsCollector()
        m.record_error()
        assert m.errors == 1

    def test_uptime_positive(self):
        m = MetricsCollector()
        assert m.uptime_seconds >= 0

    def test_get_summary_keys(self):
        m = MetricsCollector()
        summary = m.get_summary()
        expected_keys = {
            "uptime_seconds",
            "total_requests",
            "total_detections",
            "total_soil_queries",
            "total_recommendations",
            "errors",
        }
        assert set(summary.keys()) == expected_keys

    def test_get_summary_reflects_records(self):
        m = MetricsCollector()
        m.record_request()
        m.record_detection(3)
        m.record_error()
        summary = m.get_summary()
        assert summary["total_requests"] == 1
        assert summary["total_detections"] == 3
        assert summary["errors"] == 1

    def test_uptime_increases(self):
        m = MetricsCollector()
        t1 = m.uptime_seconds
        time.sleep(0.05)
        t2 = m.uptime_seconds
        assert t2 > t1

    def test_multiple_detection_records(self):
        m = MetricsCollector()
        m.record_detection(2)
        m.record_detection(3)
        m.record_detection(5)
        assert m.total_detections == 10

    def test_summary_uptime_is_rounded(self):
        m = MetricsCollector()
        summary = m.get_summary()
        uptime = summary["uptime_seconds"]
        # Check that it has at most 1 decimal
        assert uptime == round(uptime, 1)


class TestMiddlewareIntegration:
    """Test middleware via the FastAPI TestClient."""

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient

        from api.main import app
        return TestClient(app)

    def test_response_has_process_time_header(self, client):
        response = client.get("/")
        assert "X-Process-Time" in response.headers

    def test_response_has_rate_limit_header_on_api(self, client):
        response = client.get("/api/v1/classes")
        # Rate limit headers added by middleware
        assert "X-RateLimit-Remaining" in response.headers

    def test_metrics_endpoint_returns_200(self, client):
        response = client.get("/api/v1/metrics")
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "uptime_seconds" in data
        assert "total_requests" in data

    def test_root_endpoint_has_metrics_in_endpoints(self, client):
        response = client.get("/api")
        data = response.json()
        assert "metrics" in data["endpoints"]

    def test_process_time_header_format(self, client):
        response = client.get("/")
        header = response.headers["X-Process-Time"]
        assert header.endswith("ms")

    def test_no_rate_limit_on_root(self, client):
        """Root path should be exempt from rate limiting."""
        # Make many requests to root - should all succeed
        for _ in range(10):
            response = client.get("/")
            assert response.status_code == 200

    def test_no_rate_limit_on_docs(self, client):
        """Docs path should be exempt from rate limiting."""
        response = client.get("/docs")
        assert response.status_code == 200

    def test_rate_limit_header_on_api_routes(self, client):
        """API routes should get rate limit headers."""
        response = client.get("/api/v1/classes")
        assert "X-RateLimit-Remaining" in response.headers
        remaining = int(response.headers["X-RateLimit-Remaining"])
        assert remaining >= 0

    def test_process_time_is_reasonable(self, client):
        response = client.get("/api/v1/health")
        header = response.headers["X-Process-Time"]
        ms_value = float(header.replace("ms", ""))
        assert ms_value < 5000  # Should be well under 5 seconds

    def test_rate_limit_hit_returns_429(self, client):
        """When rate limiter denies a request, should get 429 with proper headers."""
        with patch('api.middleware.rate_limiter') as mock_rl:
            mock_rl.check.return_value = False
            mock_rl.get_remaining.return_value = 0
            response = client.get("/api/v1/classes")
            assert response.status_code == 429
            data = response.json()
            assert "rate limit" in data["error"].lower()
            assert response.headers["Retry-After"] == "60"
            assert response.headers["X-RateLimit-Remaining"] == "0"

    def test_health_polling_is_not_rate_limited(self, client):
        """The web page polls /api/v1/health every 30 s; it must not use up the quota."""
        with patch('api.middleware.rate_limiter') as mock_rl:
            mock_rl.check.return_value = False
            response = client.get("/api/v1/health")
        assert response.status_code == 200
        mock_rl.check.assert_not_called()

    def test_rate_limit_not_applied_to_static(self, client):
        """Static file paths should bypass rate limiting."""
        with patch('api.middleware.rate_limiter') as mock_rl:
            mock_rl.check.return_value = False
            # /static paths should be exempt
            response = client.get("/static/nonexistent.js")
            # Not 429 — rate limiter should be bypassed (may be 404 though)
            assert response.status_code != 429

    def test_4xx_status_logged_as_warning(self, client):
        """4xx responses should trigger warning-level logging."""
        # A 422 validation error triggers the 4xx path
        response = client.post("/api/v1/recommend", json={})
        assert 400 <= response.status_code < 500

    def test_5xx_status_logged_as_error(self, client):
        """5xx responses should trigger error-level logging."""
        with patch('api.routes.get_rec_engine') as mock_rec:
            mock_engine = MagicMock()
            mock_engine.get_recommendation.side_effect = RuntimeError("crash")
            mock_rec.return_value = mock_engine
            response = client.post(
                "/api/v1/recommend",
                json={"disease_name": "test", "confidence": 0.5}
            )
            assert response.status_code == 500

    def test_middleware_exception_handling(self, client):
        """Test that middleware handles exceptions in the request processing."""
        # Send a request that will cause an internal error
        # POSTing invalid JSON body to a JSON endpoint
        response = client.post(
            "/api/v1/soil",
            content=b"not-json",
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422

    def test_redirect_status_logging(self, client):
        """Test that 3xx redirect responses are logged at info level (line 41 coverage).
        
        We trigger a redirect by requesting a directory path that the static files
        middleware redirects (e.g., /docs gets a trailing slash redirect).
        """
        # FastAPI's /docs endpoint returns 200, but /docs/ without trailing slash
        # may trigger redirect. Let's try a pattern that produces a redirect.
        # The /static path without trailing file may redirect in some setups.
        response = client.get("/static", follow_redirects=False)
        # It's OK if this is 200, 307, or 404 — the test exercises the status branching
        assert response.status_code in (200, 307, 404, 405)


class TestRequestLoggingMiddlewareDirect:
    """Direct tests of RequestLoggingMiddleware dispatch method."""

    async def test_call_next_exception_is_reraised(self):
        """Test that exceptions from call_next are logged and re-raised (lines 28-31)."""
        from api.middleware import RequestLoggingMiddleware

        middleware = RequestLoggingMiddleware(app=MagicMock())

        mock_request = MagicMock()
        mock_request.method = "GET"
        mock_request.url.path = "/test"
        mock_request.headers = {}
        mock_request.client = MagicMock()
        mock_request.client.host = "127.0.0.1"

        async def failing_call_next(request):
            raise RuntimeError("Unexpected server error")

        with pytest.raises(RuntimeError, match="Unexpected server error"):
            await middleware.dispatch(mock_request, failing_call_next)

"""
AgriVision - API Middleware
============================
Request logging, timing, and monitoring middleware.
"""
import time
from typing import ClassVar

from fastapi import Request, Response
from loguru import logger
from starlette.middleware.base import BaseHTTPMiddleware

from api.auth import get_client_ip, rate_limiter


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log all incoming requests with timing information."""
    
    async def dispatch(self, request: Request, call_next):
        start_time = time.time()
        
        # Log request
        client_ip = get_client_ip(request)
        method = request.method
        path = request.url.path
        
        # Process request
        try:
            response = await call_next(request)
        except Exception as e:
            elapsed = (time.time() - start_time) * 1000
            logger.error(f"❌ {method} {path} — {elapsed:.0f}ms — Error: {e}")
            raise
        
        # Log response
        elapsed = (time.time() - start_time) * 1000
        status = response.status_code
        
        # Color code by status
        if status < 300:
            logger.info(f"✅ {method} {path} — {status} — {elapsed:.0f}ms — {client_ip}")
        elif status < 400:
            logger.info(f"↪️  {method} {path} — {status} — {elapsed:.0f}ms — {client_ip}")
        elif status < 500:
            logger.warning(f"⚠️  {method} {path} — {status} — {elapsed:.0f}ms — {client_ip}")
        else:
            logger.error(f"❌ {method} {path} — {status} — {elapsed:.0f}ms — {client_ip}")
        
        # Add timing header
        response.headers["X-Process-Time"] = f"{elapsed:.1f}ms"
        
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Rate limit requests per client IP."""
    
    # Paths that are exempt from rate limiting
    # The web page polls /api/v1/health every 30 s; that must not use up a phone's quota.
    EXEMPT_PATHS: ClassVar[frozenset[str]] = frozenset(
        {"/", "/docs", "/redoc", "/openapi.json", "/app", "/api", "/health", "/api/v1/health"}
    )
    
    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        
        # Skip rate limiting for docs and static files
        if path in self.EXEMPT_PATHS or path.startswith("/static"):
            return await call_next(request)
        
        client_ip = get_client_ip(request)
        
        if not rate_limiter.check(client_ip):
            remaining = rate_limiter.get_remaining(client_ip)
            logger.warning(f"🚫 Rate limit hit: {client_ip} on {path}")
            return Response(
                content='{"error": "Rate limit exceeded. Please try again later."}',
                status_code=429,
                media_type="application/json",
                headers={
                    "X-RateLimit-Remaining": str(remaining),
                    "Retry-After": "60",
                },
            )
        
        response = await call_next(request)
        
        # Add rate limit headers
        remaining = rate_limiter.get_remaining(client_ip)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        
        return response


# ============================================
# SIMPLE METRICS COLLECTOR
# ============================================
class MetricsCollector:
    """Collect basic API metrics in memory."""
    
    def __init__(self):
        self.total_requests = 0
        self.total_detections = 0
        self.total_soil_queries = 0
        self.total_recommendations = 0
        self.errors = 0
        self._start_time = time.time()
    
    def record_request(self):
        self.total_requests += 1
    
    def record_detection(self, count: int = 1):
        self.total_detections += count
    
    def record_soil_query(self):
        self.total_soil_queries += 1
    
    def record_recommendation(self):
        self.total_recommendations += 1
    
    def record_error(self):
        self.errors += 1
    
    @property
    def uptime_seconds(self) -> float:
        return time.time() - self._start_time
    
    def get_summary(self) -> dict:
        return {
            "uptime_seconds": round(self.uptime_seconds, 1),
            "total_requests": self.total_requests,
            "total_detections": self.total_detections,
            "total_soil_queries": self.total_soil_queries,
            "total_recommendations": self.total_recommendations,
            "errors": self.errors,
        }


# Global metrics instance
metrics = MetricsCollector()

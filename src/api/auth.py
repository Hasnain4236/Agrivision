"""
AgriVision - Authentication & Security
========================================
API key authentication and rate limiting for production use.
"""
import os
import time
import hashlib
import secrets
from typing import Optional
from fastapi import HTTPException, Security, Request
from fastapi.security import APIKeyHeader, APIKeyQuery
from loguru import logger

# ============================================
# API KEY MANAGEMENT
# ============================================
API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
API_KEY_QUERY = APIKeyQuery(name="api_key", auto_error=False)

# In production, these would be in a database
# For now, support env-based keys + a dev key
_VALID_API_KEYS: dict[str, dict] = {}
_AUTH_ENABLED = os.getenv("AUTH_ENABLED", "false").lower() == "true"
_DEV_API_KEY = os.getenv("DEV_API_KEY", "agrivision-dev-key-2025")


def _init_api_keys():
    """Initialize API keys from environment."""
    global _VALID_API_KEYS
    
    # Development key (always available when auth is enabled)
    _VALID_API_KEYS[_hash_key(_DEV_API_KEY)] = {
        "name": "Development Key",
        "tier": "dev",
        "rate_limit": 100,  # requests per minute
    }
    
    # Load additional keys from environment (comma-separated)
    extra_keys = os.getenv("API_KEYS", "")
    if extra_keys:
        for key in extra_keys.split(","):
            key = key.strip()
            if key:
                _VALID_API_KEYS[_hash_key(key)] = {
                    "name": f"Key-{key[:8]}...",
                    "tier": "standard",
                    "rate_limit": 60,
                }
    
    logger.info(f"🔑 Auth {'enabled' if _AUTH_ENABLED else 'disabled'} ({len(_VALID_API_KEYS)} keys loaded)")


def _hash_key(key: str) -> str:
    """Hash an API key for secure comparison."""
    return hashlib.sha256(key.encode()).hexdigest()


def generate_api_key() -> str:
    """Generate a new random API key."""
    return f"av-{secrets.token_urlsafe(32)}"


async def verify_api_key(
    header_key: Optional[str] = Security(API_KEY_HEADER),
    query_key: Optional[str] = Security(API_KEY_QUERY),
) -> Optional[dict]:
    """
    Verify API key from header or query parameter.
    
    When AUTH_ENABLED=false (default), all requests are allowed.
    When AUTH_ENABLED=true, a valid API key is required.
    """
    if not _AUTH_ENABLED:
        return {"name": "anonymous", "tier": "unlimited", "rate_limit": 1000}
    
    api_key = header_key or query_key
    
    if not api_key:
        raise HTTPException(
            status_code=401,
            detail="API key required. Provide via X-API-Key header or api_key query parameter.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    
    key_hash = _hash_key(api_key)
    key_info = _VALID_API_KEYS.get(key_hash)
    
    if not key_info:
        raise HTTPException(
            status_code=403,
            detail="Invalid API key.",
        )
    
    return key_info


# ============================================
# SIMPLE IN-MEMORY RATE LIMITER
# ============================================
class RateLimiter:
    """Simple token-bucket rate limiter."""
    
    def __init__(self):
        self._buckets: dict[str, list[float]] = {}
        self._default_limit = int(os.getenv("RATE_LIMIT", "60"))  # per minute
        self._window = 60  # seconds
    
    def check(self, client_id: str, limit: Optional[int] = None) -> bool:
        """
        Check if a request is allowed.
        
        Args:
            client_id: Unique identifier for the client (IP or API key)
            limit: Override the default rate limit
        
        Returns:
            True if allowed, False if rate limited
        """
        max_requests = limit or self._default_limit
        now = time.time()
        
        if client_id not in self._buckets:
            self._buckets[client_id] = []
        
        # Remove expired entries
        self._buckets[client_id] = [
            t for t in self._buckets[client_id]
            if now - t < self._window
        ]
        
        if len(self._buckets[client_id]) >= max_requests:
            return False
        
        self._buckets[client_id].append(now)
        return True
    
    def get_remaining(self, client_id: str, limit: Optional[int] = None) -> int:
        """Get remaining requests in the current window."""
        max_requests = limit or self._default_limit
        now = time.time()
        
        if client_id not in self._buckets:
            return max_requests
        
        active = [t for t in self._buckets[client_id] if now - t < self._window]
        return max(0, max_requests - len(active))


# Global rate limiter instance
rate_limiter = RateLimiter()


def get_client_ip(request: Request) -> str:
    """Extract client IP, considering reverse proxies."""
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# Initialize on import
_init_api_keys()

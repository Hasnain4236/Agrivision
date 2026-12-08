"""
AgriVision - Authentication & Rate Limiting Tests
===================================================
Tests API key verification, rate limiting, and security middleware.
"""
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from api.auth import (
    RateLimiter,
    _hash_key,
    generate_api_key,
    get_client_ip,
    verify_api_key,
)


class TestHashKey:
    """Tests for API key hashing."""

    def test_hash_returns_hex_string(self):
        result = _hash_key("test-key")
        assert isinstance(result, str)
        assert len(result) == 64  # SHA-256 hex length

    def test_same_key_same_hash(self):
        assert _hash_key("my-key") == _hash_key("my-key")

    def test_different_keys_different_hashes(self):
        assert _hash_key("key-a") != _hash_key("key-b")

    def test_empty_string_hashed(self):
        result = _hash_key("")
        assert isinstance(result, str)
        assert len(result) == 64

    def test_hash_is_deterministic(self):
        """Same input always produces same output."""
        key = "av-test-key-deterministic"
        hashes = [_hash_key(key) for _ in range(10)]
        assert len(set(hashes)) == 1

    def test_hash_only_contains_hex_chars(self):
        result = _hash_key("some-key")
        assert all(c in '0123456789abcdef' for c in result)


class TestGenerateApiKey:
    """Tests for API key generation."""

    def test_key_starts_with_prefix(self):
        key = generate_api_key()
        assert key.startswith("av-")

    def test_keys_are_unique(self):
        keys = {generate_api_key() for _ in range(100)}
        assert len(keys) == 100

    def test_key_has_sufficient_length(self):
        key = generate_api_key()
        # "av-" + 32 bytes url-safe base64 = at least 46 chars
        assert len(key) >= 40

    def test_key_is_string(self):
        key = generate_api_key()
        assert isinstance(key, str)

    def test_key_contains_no_whitespace(self):
        key = generate_api_key()
        assert ' ' not in key
        assert '\n' not in key
        assert '\t' not in key


class TestRateLimiter:
    """Tests for the in-memory rate limiter."""

    def test_allows_within_limit(self):
        limiter = RateLimiter()
        # Should allow 60 requests by default
        for _ in range(5):
            assert limiter.check("client1") is True

    def test_blocks_over_limit(self):
        limiter = RateLimiter()
        # Exhaust the limit with a very small limit
        for _ in range(3):
            limiter.check("client2", limit=3)
        assert limiter.check("client2", limit=3) is False

    def test_different_clients_independent(self):
        limiter = RateLimiter()
        for _ in range(3):
            limiter.check("client-a", limit=3)
        # client-a is exhausted
        assert limiter.check("client-a", limit=3) is False
        # client-b is still fresh
        assert limiter.check("client-b", limit=3) is True

    def test_remaining_count(self):
        limiter = RateLimiter()
        assert limiter.get_remaining("fresh-client", limit=10) == 10

        limiter.check("fresh-client", limit=10)
        assert limiter.get_remaining("fresh-client", limit=10) == 9

    def test_remaining_never_negative(self):
        limiter = RateLimiter()
        for _ in range(20):
            limiter.check("heavy-client", limit=5)
        assert limiter.get_remaining("heavy-client", limit=5) == 0

    def test_window_expiry(self):
        limiter = RateLimiter()
        limiter._window = 0.1  # 100ms window for testing

        for _ in range(3):
            limiter.check("expire-client", limit=3)
        assert limiter.check("expire-client", limit=3) is False

        # Wait for window to expire
        time.sleep(0.15)
        assert limiter.check("expire-client", limit=3) is True

    def test_unknown_client_has_full_remaining(self):
        limiter = RateLimiter()
        assert limiter.get_remaining("unknown", limit=100) == 100

    def test_check_with_default_limit(self):
        limiter = RateLimiter()
        # Default limit from env var RATE_LIMIT or 60
        assert limiter.check("default-client") is True
        remaining = limiter.get_remaining("default-client")
        assert remaining >= 0

    def test_single_request_limit(self):
        limiter = RateLimiter()
        assert limiter.check("single", limit=1) is True
        assert limiter.check("single", limit=1) is False

    def test_remaining_after_expiry(self):
        limiter = RateLimiter()
        limiter._window = 0.05
        limiter.check("expiry-rem", limit=5)
        limiter.check("expiry-rem", limit=5)
        assert limiter.get_remaining("expiry-rem", limit=5) == 3
        time.sleep(0.1)
        assert limiter.get_remaining("expiry-rem", limit=5) == 5


class TestGetClientIp:
    """Tests for IP extraction from requests."""

    def test_forwarded_header(self):
        class MockRequest:
            headers = {"X-Forwarded-For": "1.2.3.4, 5.6.7.8"}
            client = None

        ip = get_client_ip(MockRequest())
        assert ip == "1.2.3.4"

    def test_single_forwarded_ip(self):
        class MockRequest:
            headers = {"X-Forwarded-For": "10.0.0.1"}
            client = None

        ip = get_client_ip(MockRequest())
        assert ip == "10.0.0.1"

    def test_direct_client(self):
        class MockClient:
            host = "192.168.1.100"

        class MockRequest:
            headers = {}
            client = MockClient()

        ip = get_client_ip(MockRequest())
        assert ip == "192.168.1.100"

    def test_no_client_info(self):
        class MockRequest:
            headers = {}
            client = None

        ip = get_client_ip(MockRequest())
        assert ip == "unknown"

    def test_forwarded_with_spaces(self):
        class MockRequest:
            headers = {"X-Forwarded-For": " 1.2.3.4 , 5.6.7.8 "}
            client = None

        ip = get_client_ip(MockRequest())
        assert ip == "1.2.3.4"


class TestVerifyApiKey:
    """Tests for API key verification."""

    @pytest.mark.asyncio
    async def test_auth_disabled_allows_all(self):
        """When AUTH_ENABLED=false, all requests should be allowed."""
        with patch('api.auth._AUTH_ENABLED', False):
            result = await verify_api_key(header_key=None, query_key=None)
            assert result is not None
            assert result['tier'] == 'unlimited'

    @pytest.mark.asyncio
    async def test_auth_disabled_returns_anonymous(self):
        """When AUTH_ENABLED=false, user is anonymous."""
        with patch('api.auth._AUTH_ENABLED', False):
            result = await verify_api_key(header_key=None, query_key=None)
            assert result['name'] == 'anonymous'

    @pytest.mark.asyncio
    async def test_auth_enabled_no_key_raises(self):
        """When AUTH_ENABLED=true and no key provided, should raise 401."""
        from fastapi import HTTPException
        with patch('api.auth._AUTH_ENABLED', True):
            with pytest.raises(HTTPException) as exc_info:
                await verify_api_key(header_key=None, query_key=None)
            assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_auth_enabled_invalid_key_raises(self):
        """When AUTH_ENABLED=true and invalid key, should raise 403."""
        from fastapi import HTTPException
        with patch('api.auth._AUTH_ENABLED', True):
            with pytest.raises(HTTPException) as exc_info:
                await verify_api_key(header_key="invalid-key-12345", query_key=None)
            assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_auth_enabled_valid_dev_key(self):
        """When AUTH_ENABLED=true and valid dev key, should succeed."""
        with patch('api.auth._AUTH_ENABLED', True):
            dev_key = os.getenv("DEV_API_KEY", "agrivision-dev-key-2025")
            result = await verify_api_key(header_key=dev_key, query_key=None)
            assert result is not None
            assert result['name'] == 'Development Key'

    @pytest.mark.asyncio
    async def test_query_key_also_works(self):
        """API key via query parameter should also work."""
        with patch('api.auth._AUTH_ENABLED', True):
            dev_key = os.getenv("DEV_API_KEY", "agrivision-dev-key-2025")
            result = await verify_api_key(header_key=None, query_key=dev_key)
            assert result is not None


class TestInitApiKeys:
    """Tests for API key initialization."""

    def test_init_loads_dev_key(self):
        from api.auth import _VALID_API_KEYS, _hash_key
        dev_key = os.getenv("DEV_API_KEY", "agrivision-dev-key-2025")
        assert _hash_key(dev_key) in _VALID_API_KEYS

    def test_init_with_extra_keys(self):
        from api.auth import _VALID_API_KEYS, _hash_key, _init_api_keys
        with patch.dict(os.environ, {"API_KEYS": "key1,key2,key3"}):
            _init_api_keys()
            assert _hash_key("key1") in _VALID_API_KEYS
            assert _hash_key("key2") in _VALID_API_KEYS
            assert _hash_key("key3") in _VALID_API_KEYS

    def test_init_with_empty_extra_keys(self):
        from api.auth import _VALID_API_KEYS, _init_api_keys
        with patch.dict(os.environ, {"API_KEYS": ""}):
            _init_api_keys()
            # Should still have the dev key at minimum
            assert len(_VALID_API_KEYS) >= 1

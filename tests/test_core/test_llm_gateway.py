"""Tests for LLM Gateway."""
import time
import pytest
from core.llm_gateway.config import LLMConfig
from core.llm_gateway.cache import LLMCache
from core.llm_gateway.gateway import LLMGateway


class TestLLMCache:
    def test_cache_set_and_get(self, temp_dir):
        cache = LLMCache(db_path=str(temp_dir / "cache.db"), ttl=3600)
        cache.set("test prompt", "test response", "test-model", 0.7)
        result = cache.get("test prompt", "test-model", 0.7)
        assert result == "test response"

    def test_cache_miss(self, temp_dir):
        cache = LLMCache(db_path=str(temp_dir / "cache.db"), ttl=3600)
        result = cache.get("nonexistent", "model", 0.7)
        assert result is None

    def test_cache_stats(self, temp_dir):
        cache = LLMCache(db_path=str(temp_dir / "cache.db"), ttl=3600)
        stats = cache.stats()
        assert "total_entries" in stats


class TestLLMConfig:
    def test_default_config(self):
        config = LLMConfig()
        assert config.default_provider == "openrouter"
        assert config.cache_ttl == 86400

    def test_module_configs(self):
        config = LLMConfig()
        assert "m1_xai_business" in config.module_configs
        assert "m8_risk_management" in config.module_configs


class TestLLMGateway:
    def test_gateway_initialization(self):
        gateway = LLMGateway()
        assert gateway.config is not None
        assert gateway.cache is not None

class TestLLMCacheAdvanced:
    def test_cache_overwrite(self, temp_dir):
        cache = LLMCache(db_path=str(temp_dir / "cache.db"), ttl=3600)
        cache.set("prompt", "response1", "model", 0.7)
        cache.set("prompt", "response2", "model", 0.7)  # Sobrescribe
        assert cache.get("prompt", "model", 0.7) == "response2"

    def test_cache_expiration(self, temp_dir):
        cache = LLMCache(db_path=str(temp_dir / "cache.db"), ttl=1)
        cache.set("prompt", "response", "model", 0.7)
        time.sleep(1.1)  # Esperar expiración
        assert cache.get("prompt", "model", 0.7) is None

    def test_multiple_instances(self, temp_dir):
        """Múltiples instancias comparten la misma DB sin conflicts."""
        db_path = str(temp_dir / "shared.db")
        c1 = LLMCache(db_path=db_path, ttl=3600)
        c2 = LLMCache(db_path=db_path, ttl=3600)
        c1.set("key", "val", "model", 0.7)
        assert c2.get("key", "model", 0.7) == "val"
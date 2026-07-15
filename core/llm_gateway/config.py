"""Configuration for LLM providers."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from pydantic_settings import BaseSettings
from pydantic import ConfigDict
import os


@dataclass
class ModelConfig:
    """Configuration of a specific model."""
    name: str
    provider: str
    max_tokens: int = 2048
    temperature: float = 0.7
    is_free: bool = True
    description: str = ""


@dataclass
class ProviderConfig:
    """Configuration of an LLM provider."""
    name: str
    api_key_env: str
    base_url: Optional[str] = None
    models: List[ModelConfig] = field(default_factory=list)
    rate_limit_rpm: int = 60
    timeout: int = 60
    default_model: Optional[str] = None

    @property
    def api_key(self) -> Optional[str]:
        return os.getenv(self.api_key_env)

    @property
    def is_available(self) -> bool:
        return bool(self.api_key)


class LLMConfig(BaseSettings):
    """Global configuration for LLM Gateway."""
    model_config = ConfigDict(env_prefix="LLM_", env_file=".env", extra="ignore")

    default_provider: str = "openrouter"
    cache_ttl: int = 86400
    max_retries: int = 3
    timeout: int = 60
    fallback_enabled: bool = True

    module_configs: Dict[str, Dict] = field(default_factory=lambda: {
        "m1_xai_business": {
            "provider": "openrouter",
            "model": "meta-llama/llama-3.1-8b-instruct",
            "system_prompt": "You are an XAI expert. Explain model predictions in clear business language.",
        },
        "m2_xai_vision": {
            "provider": "google",
            "model": "gemini-2.0-flash",
            "system_prompt": "You are a computer vision XAI expert. Describe important image regions.",
        },
        "m3_xai_nlp": {
            "provider": "openrouter",
            "model": "meta-llama/llama-3.1-8b-instruct",
            "system_prompt": "You are an NLP XAI expert. Explain which tokens drove the decision.",
        },
        "m4_responsible_ai": {
            "provider": "groq",
            "model": "llama-3.3-70b-versatile",
            "system_prompt": "You are a Responsible AI expert. Analyze fairness and provide recommendations.",
        },
        "m5_trustworthy_ai": {
            "provider": "groq",
            "model": "llama-3.3-70b-versatile",
            "system_prompt": "You are a Trustworthy AI expert. Explain confidence and uncertainty.",
        },
        "m6_ai_security": {
            "provider": "openrouter",
            "model": "meta-llama/llama-3.1-8b-instruct",
            "system_prompt": "You are an AI Security expert. Explain vulnerabilities.",
        },
        "m7_mlops_monitor": {
            "provider": "google",
            "model": "gemini-2.0-flash",
            "system_prompt": "You are an MLOps expert. Summarize monitoring metrics.",
        },
        "m8_risk_management": {
            "provider": "groq",
            "model": "llama-3.3-70b-versatile",
            "system_prompt": "You are an AI Risk expert. Assess risk scenarios.",
        },
    })


def get_default_providers() -> List[ProviderConfig]:
    """Returns provider configuration with CORRECT models."""
    return [
        ProviderConfig(
            name="openrouter",
            api_key_env="OPENROUTER_API_KEY",
            default_model="meta-llama/llama-3.1-8b-instruct",
            models=[
                ModelConfig(
                    name="meta-llama/llama-3.2-3b-instruct:free",
                    provider="openrouter",
                    description="Llama 3.2 3B - Free, fast"
                ),
                ModelConfig(
                    name="meta-llama/llama-3.1-8b-instruct:free",
                    provider="openrouter",
                    description="Llama 3.1 8B - Free (may be discontinued)"
                ),
                ModelConfig(
                    name="meta-llama/llama-3.1-8b-instruct",
                    provider="openrouter",
                    is_free=False,
                    description="Llama 3.1 8B - Paid (~$0.06/1M tokens)"
                ),
                ModelConfig(
                    name="google/gemma-2-9b-it:free",
                    provider="openrouter",
                    description="Gemma 2 9B - Free"
                ),
                ModelConfig(
                    name="mistralai/mistral-7b-instruct:free",
                    provider="openrouter",
                    description="Mistral 7B - Free"
                ),
            ],
        ),
        ProviderConfig(
            name="groq",
            api_key_env="GROQ_API_KEY",
            default_model="llama-3.3-70b-versatile",
            models=[
                ModelConfig(
                    name="llama-3.3-70b-versatile",
                    provider="groq",
                    description="Llama 3.3 70B - Free, very fast"
                ),
                ModelConfig(
                    name="llama-3.1-8b-instant",
                    provider="groq",
                    description="Llama 3.1 8B - Free, instant"
                ),
                ModelConfig(
                    name="mixtral-8x7b-32768",
                    provider="groq",
                    description="Mixtral 8x7B - Free, 32K context"
                ),
                ModelConfig(
                    name="gemma2-9b-it",
                    provider="groq",
                    description="Gemma 2 9B - Free"
                ),
            ],
        ),
        ProviderConfig(
            name="google",
            api_key_env="GOOGLE_API_KEY",
            default_model="gemini-2.0-flash",
            models=[
                ModelConfig(
                    name="gemini-2.0-flash",
                    provider="google",
                    description="Gemini 2.0 Flash - Free, fast"
                ),
                ModelConfig(
                    name="gemini-1.5-flash",
                    provider="google",
                    description="Gemini 1.5 Flash - Free"
                ),
                ModelConfig(
                    name="gemini-1.5-pro",
                    provider="google",
                    is_free=False,
                    description="Gemini 1.5 Pro - Paid, high quality"
                ),
            ],
        ),
    ]
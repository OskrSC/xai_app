"""Main LLM Gateway with multi-provider fallback and rate limiting."""
from typing import Any, Dict, List, Optional
import time
from collections import defaultdict
from threading import Lock
import litellm
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from loguru import logger

from core.llm_gateway.config import LLMConfig, ProviderConfig, get_default_providers
from core.llm_gateway.cache import LLMCache


# ============ Rate Limiter ============
class RateLimiter:
    """Rate limiter por provider con backoff exponencial."""
    
    def __init__(self):
        self._calls: Dict[str, List[float]] = defaultdict(list)
        self._lock = Lock()
        self._limits = {
            "openrouter": 60,   # requests por minuto
            "groq": 30,
            "google": 15,
        }
        self._window = 60  # segundos
    
    def wait_if_needed(self, provider: str) -> float:
        """Espera si es necesario y retorna tiempo de espera."""
        with self._lock:
            now = time.time()
            limit = self._limits.get(provider, 30)
            calls = self._calls[provider]
            
            # Limpiar llamadas antiguas
            calls = [t for t in calls if now - t < self._window]
            self._calls[provider] = calls
            
            if len(calls) >= limit:
                oldest = calls[0]
                wait_time = self._window - (now - oldest) + 0.5
                return max(0, wait_time)
            return 0
    
    def record_call(self, provider: str):
        """Registra una llamada exitosa."""
        with self._lock:
            self._calls[provider].append(time.time())


# ============ Gateway ============
class LLMGateway:
    """Unified LLM Gateway with fallback chain, caching and rate limiting."""

    def __init__(self, config: Optional[LLMConfig] = None, 
                 providers: Optional[List[ProviderConfig]] = None,
                 cache: Optional[LLMCache] = None):
        self.config = config or LLMConfig()
        self.providers = providers or get_default_providers()
        self.cache = cache or LLMCache(ttl=self.config.cache_ttl)
        self._rate_limiter = RateLimiter()  # <-- Inicialización del rate limiter
        self._setup_litellm()

    def _setup_litellm(self):
        import os
        provider_keys = {
            "openrouter": "OPENROUTER_API_KEY",
            "groq": "GROQ_API_KEY",
            "google": "GOOGLE_API_KEY",
        }
        for provider, env_var in provider_keys.items():
            api_key = os.getenv(env_var)
            if api_key:
                logger.debug(f"API key configurada para {provider}")

    def _get_provider_chain(self, preferred: Optional[str] = None) -> List[ProviderConfig]:
        if preferred:
            pref = next((p for p in self.providers if p.name == preferred and p.is_available), None)
            if pref:
                others = [p for p in self.providers if p.name != preferred and p.is_available]
                return [pref] + others
        return [p for p in self.providers if p.is_available]

    def _get_model_for_provider(self, provider: ProviderConfig, requested_model: Optional[str]) -> str:
        if not requested_model:
            return provider.default_model or (provider.models[0].name if provider.models else "")
        for model_config in provider.models:
            if model_config.name == requested_model:
                return requested_model
        logger.warning(
            f"Modelo '{requested_model}' no pertenece a {provider.name}. "
            f"Usando default: {provider.default_model}"
        )
        return provider.default_model or (provider.models[0].name if provider.models else "")

    def _format_model_for_litellm(self, provider_name: str, model: str) -> str:
        valid_prefixes = ["openrouter", "groq", "gemini", "anthropic", "openai", "mistral"]
        if "/" in model:
            prefix = model.split("/")[0]
            if prefix in valid_prefixes:
                return model
        if provider_name == "openrouter":
            return f"openrouter/{model}"
        elif provider_name == "groq":
            return f"groq/{model}"
        elif provider_name == "google":
            return f"gemini/{model}"
        else:
            return model

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=2, max=10),
           retry=retry_if_exception_type((litellm.exceptions.RateLimitError,)))
    def _call_provider(self, provider: ProviderConfig, model: str, messages: List[Dict],
                       temperature: float = 0.7, max_tokens: int = 2048, **kwargs) -> str:
        # Rate limiting
        wait_time = self._rate_limiter.wait_if_needed(provider.name)
        if wait_time > 0:
            logger.info(f"Rate limit para {provider.name}, esperando {wait_time:.2f}s")
            time.sleep(wait_time)

        api_key = provider.api_key
        if not api_key:
            raise ValueError(f"No API key for {provider.name}")

        correct_model = self._get_model_for_provider(provider, model)
        formatted_model = self._format_model_for_litellm(provider.name, correct_model)
        
        request_kwargs = {
            "model": formatted_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "api_key": api_key,
            **kwargs
        }

        logger.debug(f"Llamando a {provider.name} con modelo: {formatted_model}")
        response = litellm.completion(**request_kwargs)
        
        # Registrar llamada exitosa
        self._rate_limiter.record_call(provider.name)
        
        return response.choices[0].message.content

    def complete(self, prompt: str, system_prompt: Optional[str] = None,
                 module_id: Optional[str] = None, provider: Optional[str] = None,
                 model: Optional[str] = None, temperature: float = 0.7,
                 max_tokens: int = 2048, use_cache: bool = True, **kwargs) -> str:
        if module_id and module_id in self.config.module_configs:
            mc = self.config.module_configs[module_id]
            provider = provider or mc.get("provider")
            model = model or mc.get("model")
            system_prompt = system_prompt or mc.get("system_prompt")

        provider = provider or self.config.default_provider

        cache_key = f"{provider}_{model}_{prompt[:100]}"
        if use_cache:
            cached = self.cache.get(cache_key, model or "default", temperature, **kwargs)
            if cached:
                logger.debug(f"Cache hit para: {cache_key[:50]}...")
                return cached

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        provider_chain = self._get_provider_chain(provider)
        if not provider_chain:
            raise RuntimeError("No LLM providers available. Configura al menos una API key en .env")

        last_error = None
        for prov in provider_chain:
            try:
                response = self._call_provider(prov, model, messages, temperature, max_tokens, **kwargs)
                if use_cache:
                    self.cache.set(cache_key, response, model or "default", temperature,
                                  {"provider": prov.name, "module": module_id}, **kwargs)
                logger.info(f"✅ LLM call exitosa con {prov.name}")
                return response
            except Exception as e:
                logger.warning(f"❌ Provider {prov.name} failed: {str(e)[:200]}")
                last_error = e
                continue

        raise RuntimeError(f"All providers failed. Last error: {last_error}")

    def get_cache_stats(self) -> Dict[str, Any]:
        return self.cache.stats()

    def get_available_providers(self) -> List[str]:
        return [p.name for p in self.providers if p.is_available]

    def get_provider_models(self, provider_name: str) -> List[Dict[str, Any]]:
        provider = next((p for p in self.providers if p.name == provider_name), None)
        if not provider:
            return []
        return [
            {
                "name": m.name,
                "is_free": m.is_free,
                "description": m.description,
            }
            for m in provider.models
        ]


_gateway_instance: Optional[LLMGateway] = None

def get_llm_gateway() -> LLMGateway:
    global _gateway_instance
    if _gateway_instance is None:
        _gateway_instance = LLMGateway()
    return _gateway_instance
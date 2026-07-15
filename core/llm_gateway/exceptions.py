
"""Excepciones específicas del LLM Gateway."""
class LLMProviderError(Exception):
    pass

class LLMRateLimitError(LLMProviderError):
    pass

class LLMAuthenticationError(LLMProviderError):
    pass

class LLMTimeoutError(LLMProviderError):
    pass

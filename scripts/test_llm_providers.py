"""Test de diagnóstico de providers LLM."""
from loguru import logger
from core.llm_gateway import get_llm_gateway


def main():
    logger.info("=== Test LLM Providers ===")
    
    gateway = get_llm_gateway()
    
    # 1. Ver providers disponibles
    available = gateway.get_available_providers()
    logger.info(f"Providers disponibles: {available}")
    
    if not available:
        logger.error("❌ No hay providers disponibles. Configura al menos una API key en .env")
        return
    
    # 2. Mostrar modelos de cada provider
    for provider in available:
        models = gateway.get_provider_models(provider)
        logger.info(f"\n📦 {provider.upper()} - Modelos disponibles:")
        for model in models:
            free_tag = "🆓" if model["is_free"] else "💰"
            logger.info(f"  {free_tag} {model['name']} - {model['description']}")
    
    # 3. Test simple con cada provider (usando su modelo default)
    test_prompt = "Responde solo con 'OK' si puedes leer este mensaje."
    
    for provider in available:
        logger.info(f"\n--- Testing {provider} ---")
        try:
            response = gateway.complete(
                prompt=test_prompt,
                provider=provider,
                temperature=0.1,
                max_tokens=10,
                use_cache=False,
            )
            logger.info(f"✅ {provider}: {response}")
        except Exception as e:
            logger.error(f"❌ {provider}: {str(e)[:300]}")
    
    # 4. Estadísticas
    stats = gateway.get_cache_stats()
    logger.info(f"\n📊 Cache stats: {stats}")


if __name__ == "__main__":
    main()
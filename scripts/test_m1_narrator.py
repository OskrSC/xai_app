"""Prueba del narrador LLM del módulo M1."""
from loguru import logger
from modules.m1_xai_business import M1Service


def main():
    logger.info("=== Test Módulo M1: Narrador LLM ===")

    # 1. Crear servicio
    service = M1Service()

    # 2. Ejecutar pipeline completo con narración
    logger.info("\n--- Pipeline con Narración: Breast Cancer + XGBoost ---")
    try:
        result = service.narrate_explanations(
            dataset_name="breast_cancer",
            model_name="xgboost",
            level="full",
        )
    except Exception as e:
        logger.error(f"Error en narración: {e}")
        logger.info("Intentando con fallback estático...")
        # Si falla por API key, el fallback estático debería funcionar
        result = service.run_full_pipeline("breast_cancer", "xgboost")

    # 3. Mostrar resultados
    logger.info(f"\nDataset: {result['dataset']['name']}")
    logger.info(f"Modelo: {result['model']['name']}")
    logger.info(f"Métricas: {result['model']['metrics']}")

    # 4. Mostrar narrativas
    narrations = result.get("narrations", {})
    if narrations:
        for method, narration_data in narrations.items():
            if method == "_comparison":
                logger.info(f"\n{'='*60}")
                logger.info(f"📊 COMPARACIÓN ENTRE MÉTODOS")
                logger.info(f"{'='*60}")
                logger.info(f"Resumen ejecutivo:\n{narration_data.get('executive_summary', 'N/A')}")
                logger.info(f"Features de consenso: {narration_data.get('consensus_features', [])}")
                logger.info(f"Método recomendado: {narration_data.get('recommended_method', 'N/A')}")
                continue

            if "error" in narration_data:
                logger.error(f"  {method}: ERROR - {narration_data['error']}")
                continue

            logger.info(f"\n{'='*60}")
            logger.info(f"📝 NARRATIVA - MÉTODO: {method.upper()}")
            logger.info(f"{'='*60}")

            # Global
            if "global" in narration_data:
                g = narration_data["global"]
                logger.info(f"\n🎯 [GLOBAL] Resumen Ejecutivo:")
                logger.info(f"   {g.get('executive_summary', 'N/A')}")
                logger.info(f"\n🔬 [GLOBAL] Explicación Técnica:")
                logger.info(f"   {g.get('technical_explanation', 'N/A')[:300]}...")
                logger.info(f"\n💡 [GLOBAL] Key Insights:")
                for insight in g.get("key_insights", [])[:3]:
                    logger.info(f"   • {insight}")
                logger.info(f"\n⚠️  [GLOBAL] Caveats:")
                for caveat in g.get("caveats", [])[:3]:
                    logger.info(f"   • {caveat}")

            # Local (primera instancia)
            if "local" in narration_data and narration_data["local"]:
                l = narration_data["local"][0]
                logger.info(f"\n🎯 [LOCAL - Instancia 0] Resumen Ejecutivo:")
                logger.info(f"   {l.get('executive_summary', 'N/A')}")
                logger.info(f"\n💡 [LOCAL] Key Insights:")
                for insight in l.get("key_insights", [])[:3]:
                    logger.info(f"   • {insight}")

    # 5. Estadísticas
    if "narrator_stats" in result:
        logger.info(f"\n{'='*60}")
        logger.info(f"📊 ESTADÍSTICAS DEL NARRADOR")
        logger.info(f"{'='*60}")
        stats = result["narrator_stats"]
        logger.info(f"  LLM calls (misses): {stats.get('misses', 0)}")
        logger.info(f"  Fallbacks usados: {stats.get('fallbacks', 0)}")
        if "llm_cache_stats" in stats:
            cache = stats["llm_cache_stats"]
            logger.info(f"  Cache entries: {cache.get('total_entries', 0)}")
            logger.info(f"  Cache hits: {cache.get('total_hits', 0)}")

    logger.info(f"\n✅ Test M1 Narrador completado")


if __name__ == "__main__":
    main()
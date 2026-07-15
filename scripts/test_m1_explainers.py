"""Prueba completa de explicadores del módulo M1."""
from loguru import logger
from modules.m1_xai_business import M1Service, SHAP_AVAILABLE, LIME_AVAILABLE, ELI5_AVAILABLE


def main():
    logger.info("=== Test Módulo M1: Explicadores ===")

    # 1. Verificar disponibilidad
    availability = M1Service.get_availability()
    logger.info(f"Disponibilidad: {availability}")

    if not any(availability.values()):
        logger.error("No hay métodos de explicabilidad disponibles!")
        logger.error("Instala al menos uno: pip install shap lime eli5")
        return

    # 2. Crear servicio
    service = M1Service()

    # 3. Pipeline completo con Breast Cancer + XGBoost
    logger.info("\n--- Test 1: Breast Cancer + XGBoost ---")
    methods = []
    if SHAP_AVAILABLE:
        methods.append("shap")
    if LIME_AVAILABLE:
        methods.append("lime")
    if ELI5_AVAILABLE:
        methods.append("eli5")

    result = service.run_full_pipeline(
        dataset_name="breast_cancer",
        model_name="xgboost",
        explainer_methods=methods,
    )

    # 4. Mostrar resultados
    logger.info(f"\nDataset: {result['dataset']['name']}")
    logger.info(f"Modelo: {result['model']['name']}")
    logger.info(f"Métricas: {result['model']['metrics']}")

    for method, exps in result["explanations"].items():
        if "error" in exps:
            logger.error(f"  {method}: ERROR - {exps['error']}")
            continue

        logger.info(f"\n  Método: {exps['method_used']}")

        # Global
        global_exp = exps["global"]
        top_features = global_exp.top_features(n=5)
        logger.info(f"  Top 5 features (global):")
        for feat, imp in top_features:
            logger.info(f"    - {feat}: {imp:.4f}")

        # Local (primera instancia)
        if exps["local"]:
            local_exp = exps["local"][0]
            logger.info(f"  Instancia 0 - Predicción: {local_exp.prediction}, Confianza: {local_exp.confidence}")
            top_local = local_exp.top_features(n=5)
            logger.info(f"  Top 5 features (local):")
            for feat, imp in top_local:
                logger.info(f"    - {feat}: {imp:.4f}")

    # 5. Comparación de modelos
    logger.info("\n--- Test 2: Comparación de Modelos ---")
    comparison = service.compare_models("breast_cancer")
    for model_name, metrics in comparison["comparisons"].items():
        if "error" in metrics:
            logger.error(f"  {model_name}: ERROR - {metrics['error']}")
        else:
            logger.info(f"  {model_name}: accuracy={metrics.get('accuracy', 0):.4f}, "
                       f"f1={metrics.get('f1', 0):.4f}")

    logger.info("\n✅ Test M1 Explicadores completado exitosamente")


if __name__ == "__main__":
    main()
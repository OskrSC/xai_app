
## ✅ Verificación de la Sub-fase 1.1
"""Prueba básica del módulo M1."""
from loguru import logger
from modules.m1_xai_business import DatasetLoader, ModelTrainer


def main():
    logger.info("=== Test Módulo M1: XAI Business ===")

    # 1. Cargar dataset
    X, y, meta = DatasetLoader.load("breast_cancer")
    logger.info(f"Dataset: {meta['name']} - {meta['description']}")

    # 2. Preprocesar
    data = DatasetLoader.preprocess(X, y)
    logger.info(f"Train: {data['X_train'].shape}, Test: {data['X_test'].shape}")

    # 3. Entrenar los 3 modelos
    trainer = ModelTrainer()
    for model_name in ["xgboost", "random_forest", "logistic_regression"]:
        result = trainer.train(
            model_name=model_name,
            task="classification",
            X_train=data["X_train"].values,
            y_train=data["y_train"],
            X_test=data["X_test"].values,
            y_test=data["y_test"],
            feature_names=data["feature_names"],
        )
        logger.info(f"{model_name}: {result['metrics']}")

    logger.info("✅ Test M1 completado exitosamente")


if __name__ == "__main__":
    main()
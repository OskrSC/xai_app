"""Prueba de rendimiento del módulo M1."""
import time
from loguru import logger
from modules.m1.services import M1Service

def main():
    logger.info("=== Test Rendimiento M1 ===")
    
    service = M1Service()
    
    # 1. Probar SHAP optimizado
    start = time.time()
    result = service.run_full_pipeline("breast_cancer", "xgboost", ["shap"])
    elapsed = time.time() - start
    logger.info(f"SHAP optimizado: {elapsed:.2f}s")
    
    # 2. Probar caché de explicaciones
    start = time.time()
    result2 = service.run_full_pipeline("breast_cancer", "xgboost", ["shap"])
    elapsed2 = time.time() - start
    logger.info(f"SHAP desde caché: {elapsed2:.2f}s (debería ser mucho más rápido)")
    
    # 3. Estadísticas de caché
    stats = service.explanation_cache.stats()
    logger.info(f"Estadísticas caché: {stats}")

if __name__ == "__main__":
    main()
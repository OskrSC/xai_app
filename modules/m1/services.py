"""Servicio orquestador del módulo M1 con caché y lazy loading."""
from typing import Any, Dict, List, Literal, Optional
import numpy as np
import pandas as pd
from loguru import logger

from modules.m1.config import M1Config
from modules.m1.datasets import DatasetLoader
from modules.m1.models import ModelTrainer
from modules.m1.explainers import (
    ExplainerFactory,
    Explanation,
    SHAP_AVAILABLE,
    LIME_AVAILABLE,
    ELI5_AVAILABLE,
)
from modules.m1.cache import ExplanationCache  # Nuevo


class M1Service:
    """Servicio principal del Módulo M1: XAI Business con caché y lazy loading."""

    def __init__(self, model_registry=None):
        self.model_registry = model_registry
        self.trainer = ModelTrainer(model_registry=model_registry)
        self._cache: Dict[str, Any] = {}  # Caché de resultados de pipeline
        self._models: Dict[str, Any] = {}  # Caché de modelos cargados (lazy)
        self.explanation_cache = ExplanationCache()  # Caché de explicaciones

    def run_full_pipeline(
        self,
        dataset_name: str,
        model_name: str,
        explainer_methods: Optional[List[Literal["shap", "lime", "eli5"]]] = None,
    ) -> Dict[str, Any]:
        """Ejecuta el pipeline completo: datos → modelo → explicaciones."""
        logger.info(f"=== Pipeline M1: {dataset_name} + {model_name} ===")

        # 1. Cargar y preprocesar datos
        dataset_config = M1Config.get_dataset(dataset_name)
        X, y, metadata = DatasetLoader.load(dataset_name)
        data = DatasetLoader.preprocess(
            X, y,
            categorical_features=dataset_config.categorical_features,
        )

        # 2. Entrenar modelo (o cargar desde lazy)
        model = self._load_or_train_model(dataset_name, model_name, data, dataset_config.task)
        if model is None:
            raise RuntimeError(f"No se pudo obtener modelo para {model_name}")

        # 3. Resolver métodos de explicación
        if explainer_methods is None or "auto" in explainer_methods:
            resolved_methods = []
            if SHAP_AVAILABLE:
                resolved_methods.append("shap")
            if LIME_AVAILABLE:
                resolved_methods.append("lime")
            if ELI5_AVAILABLE:
                resolved_methods.append("eli5")
            logger.info(f"Resolviendo 'auto' a métodos: {resolved_methods}")
            explainer_methods = resolved_methods
        else:
            explainer_methods = [m for m in explainer_methods if m in ["shap", "lime", "eli5"]]

        # 4. Generar explicaciones SIN caché
        explanations = {}
        for method in explainer_methods:
            '''cache_key = f"{dataset_name}_{model_name}_{method}"
            cached = self.explanation_cache.get(dataset_name, model_name, method)
            if cached:
                logger.info(f"✅ Explicación {method} cacheada encontrada")
                explanations[method] = cached
                continue'''

            try:
                logger.info(f"Generando explicaciones con método: {method}")
                exps = self._generate_explanations(
                    method=method,
                    model=model,
                    task=dataset_config.task,
                    X_train=data["X_train"].values,
                    X_test=data["X_test"].values,
                    y_test=data["y_test"],
                    feature_names=data["feature_names"],
                )
                explanations[method] = exps
                # Guardar en caché
                #self.explanation_cache.set(dataset_name, model_name, method, exps)
                logger.info(f"✅ Explicaciones con {method} generadas y cacheadas")
            except Exception as e:
                logger.error(f"Error con método {method}: {e}")
                explanations[method] = {"error": str(e)}

        result = {
            "dataset": metadata,
            "model": {
                "name": model_name,
                "type": type(model).__name__,
                "metrics": self._get_model_metrics(model, data, dataset_config.task),
            },
            "data_split": {
                "X_train_shape": data["X_train"].shape,
                "X_test_shape": data["X_test"].shape,
                "feature_names": data["feature_names"],
            },
            "explanations": explanations,
        }

        # Cache del resultado del pipeline
        cache_key = f"{dataset_name}_{model_name}"
        self._cache[cache_key] = result

        logger.info(f"✅ Pipeline completado: {cache_key}")
        logger.info(f"Métodos en explicaciones: {list(explanations.keys())}")
        return result

    def _load_or_train_model(self, dataset_name: str, model_name: str, data: Dict, task: str):
        """Carga modelo desde caché o entrena si no existe."""
        key = f"{dataset_name}_{model_name}"
        if key in self._models:
            logger.info(f"Modelo {model_name} cargado desde caché")
            return self._models[key]

        # Intentar cargar desde MLflow
        if self.model_registry:
            try:
                runs = self.model_registry.search_runs(module_id="m1")
                for run in runs:
                    if run.get("tags.dataset") == dataset_name and run.get("tags.model") == model_name:
                        model = self.model_registry.load_model(run["artifact_uri"])
                        self._models[key] = model
                        logger.info(f"Modelo {model_name} cargado desde MLflow")
                        return model
            except Exception as e:
                logger.warning(f"No se pudo cargar desde MLflow: {e}")

        # Entrenar nuevo modelo
        logger.info(f"Entrenando modelo {model_name} desde cero")
        train_result = self.trainer.train(
            model_name=model_name,
            task=task,
            X_train=data["X_train"].values,
            y_train=data["y_train"],
            X_test=data["X_test"].values,
            y_test=data["y_test"],
            feature_names=data["feature_names"],
            run_name=f"m1_{dataset_name}_{model_name}",
        )
        model = train_result["model"]
        self._models[key] = model
        return model

    def _get_model_metrics(self, model, data, task):
        """Calcula métricas del modelo (usado para el resultado)."""
        from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
        X_test = data["X_test"].values
        y_test = data["y_test"]
        y_pred = model.predict(X_test)
        if task == "classification":
            return {
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "f1": float(f1_score(y_test, y_pred, average="weighted")),
            }
        else:
            return {
                "mse": float(mean_squared_error(y_test, y_pred)),
                "r2": float(r2_score(y_test, y_pred)),
            }

    def _generate_explanations(
        self,
        method: str,
        model,
        task: str,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: List[str],
    ) -> Dict[str, Explanation]:
        """Genera explicaciones globales y locales."""
        explainer = ExplainerFactory.create(
            method=method,
            model=model,
            feature_names=feature_names,
            task=task,
            training_data=X_train,
            X_val=X_test,
            y_val=y_test,
        )

        # Explicación global
        global_exp = explainer.explain_global(X_test)

        # Explicaciones locales (primeras 5 instancias)
        local_exps = []
        n_local = min(5, X_test.shape[0])
        for i in range(n_local):
            try:
                local_exp = explainer.explain_local(X_test, instance_index=i)
                local_exps.append(local_exp)
            except Exception as e:
                logger.warning(f"Error en explicación local {i}: {e}")

        return {
            "global": global_exp,
            "local": local_exps,
            "method_used": method,
        }

    def get_cached_result(self, dataset_name: str, model_name: str) -> Optional[Dict[str, Any]]:
        """Recupera resultado del pipeline cacheado."""
        return self._cache.get(f"{dataset_name}_{model_name}")

    def compare_models(
        self,
        dataset_name: str,
        model_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Compara múltiples modelos en el mismo dataset."""
        model_names = model_names or list(M1Config.MODELS.keys())
        dataset_config = M1Config.get_dataset(dataset_name)

        X, y, metadata = DatasetLoader.load(dataset_name)
        data = DatasetLoader.preprocess(X, y, categorical_features=dataset_config.categorical_features)

        comparisons = {}
        for model_name in model_names:
            try:
                model = self._load_or_train_model(dataset_name, model_name, data, dataset_config.task)
                metrics = self._get_model_metrics(model, data, dataset_config.task)
                comparisons[model_name] = metrics
            except Exception as e:
                logger.error(f"Error entrenando {model_name}: {e}")
                comparisons[model_name] = {"error": str(e)}

        return {
            "dataset": metadata,
            "comparisons": comparisons,
        }

    def narrate_explanations(
        self,
        dataset_name: str,
        model_name: str,
        level: str = "full",
    ) -> Dict[str, Any]:
        """Genera narrativas para todas las explicaciones de un pipeline."""
        from modules.m1.llm_narrator import Narrator

        result = self.get_cached_result(dataset_name, model_name)
        if result is None:
            result = self.run_full_pipeline(dataset_name, model_name)

        narrator = Narrator()
        narrations = {}

        logger.info("=" * 60)
        logger.info("INICIANDO NARRACIÓN")
        logger.info("=" * 60)
        logger.info(f"Dataset: {dataset_name}, Modelo: {model_name}")
        logger.info(f"Métodos en result['explanations']: {list(result['explanations'].keys())}")

        for method, exps in result["explanations"].items():
            logger.info(f"\n--- Procesando método: {method} ---")

            if "error" in exps:
                logger.warning(f"Método {method} tiene error: {exps['error']}")
                narrations[method] = {"error": exps["error"]}
                continue

            if "global" not in exps:
                logger.error(f"Método {method} no tiene 'global'")
                narrations[method] = {"error": "No global explanation available"}
                continue

            try:
                logger.info(f"Generando narrativa global para {method}...")
                global_narration = narrator.narrate(
                    explanation=exps["global"],
                    dataset_metadata=result["dataset"],
                    model_metadata=result["model"],
                    level=level,
                )
                narrations[method] = {"global": global_narration}
                logger.info(f"✅ Narrativa global para {method} generada")

                local_exps = exps.get("local", [])
                logger.info(f"Método {method} tiene {len(local_exps)} explicaciones locales")

                local_narrations = []
                for i, local_exp in enumerate(local_exps):
                    try:
                        local_narration = narrator.narrate(
                            explanation=local_exp,
                            dataset_metadata=result["dataset"],
                            model_metadata=result["model"],
                            level=level,
                        )
                        local_narrations.append(local_narration)
                    except Exception as e:
                        logger.warning(f"Error en instancia local {i} de {method}: {e}")
                        continue

                narrations[method]["local"] = local_narrations
                logger.info(f"✅ {len(local_narrations)} narrativas locales para {method}")

            except Exception as e:
                logger.error(f"❌ ERROR narrando método {method}: {e}")
                import traceback
                logger.error(traceback.format_exc())
                narrations[method] = {"error": str(e)}

        successful_methods = [m for m, n in narrations.items() if "error" not in n]
        logger.info(f"Métodos exitosos: {successful_methods}")

        if len(successful_methods) >= 2:
            try:
                logger.info("Generando narrativa de comparación...")
                global_exps = {
                    m: result["explanations"][m]["global"]
                    for m in successful_methods
                }
                comparison = narrator.narrate_comparison(
                    explanations=global_exps,
                    dataset_metadata=result["dataset"],
                    model_metadata=result["model"],
                )
                narrations["_comparison"] = comparison
            except Exception as e:
                logger.warning(f"Error en comparación: {e}")

        result["narrations"] = narrations
        result["narrator_stats"] = narrator.get_stats()

        logger.info("=" * 60)
        logger.info("RESUMEN DE NARRACIÓN")
        logger.info("=" * 60)
        logger.info(f"Métodos narrados: {list(narrations.keys())}")
        logger.info("=" * 60)

        return result

    @staticmethod
    def get_availability() -> Dict[str, bool]:
        """Retorna disponibilidad de métodos de explicabilidad."""
        return ExplainerFactory.available_methods()
"""Definición y entrenamiento de modelos ML para el módulo M1."""
from typing import Any, Dict, Optional
import numpy as np
import joblib
from pathlib import Path
from loguru import logger
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, mean_squared_error, mean_absolute_error, r2_score,
)
import xgboost as xgb

from modules.m1.config import M1Config


class ModelFactory:
    """Fábrica de modelos ML."""

    @staticmethod
    def create(model_name: str, task: str) -> BaseEstimator:
        """Crea un modelo no entrenado según nombre y tarea."""
        config = M1Config.get_model(model_name)
        params = config.hyperparameters.copy()

        if config.model_type == "xgboost":
            # 🔧 Eliminar use_label_encoder (deprecado en XGBoost 2.0+)
            params.pop("use_label_encoder", None)
            
            if task == "classification":
                return xgb.XGBClassifier(**params, eval_metric="logloss")
            else:
                return xgb.XGBRegressor(**params)

        elif config.model_type == "random_forest":
            if task == "classification":
                return RandomForestClassifier(**params)
            else:
                return RandomForestRegressor(**params)

        elif config.model_type == "logistic_regression":
            if task == "classification":
                return LogisticRegression(**params)
            else:
                return LinearRegression()  # Fallback a regresión lineal

        raise ValueError(f"Modelo no soportado: {model_name}")


class ModelTrainer:
    """Entrenador de modelos con tracking en MLflow."""

    def __init__(self, model_registry=None):
        self.model_registry = model_registry

    def train(
        self,
        model_name: str,
        task: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: list,
        run_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Entrena un modelo y retorna métricas + modelo entrenado."""
        logger.info(f"Entrenando modelo: {model_name} ({task})")

        # Crear modelo
        model = ModelFactory.create(model_name, task)

        # MLflow tracking (si está disponible)
        if self.model_registry:
            try:
                run = self.model_registry.start_run(
                    run_name=run_name or f"m1_{model_name}_{task}",
                    module_id="m1",
                    tags={"model": model_name, "task": task},
                )
                self.model_registry.log_params(M1Config.get_model(model_name).hyperparameters)
            except Exception as e:
                logger.warning(f"MLflow no disponible: {e}")
                run = None
        else:
            run = None

        # Entrenar
        model.fit(X_train, y_train)

        # Predecir
        y_pred = model.predict(X_test)

        # Calcular métricas
        if task == "classification":
            metrics = self._classification_metrics(y_test, y_pred, model, X_test)
        else:
            metrics = self._regression_metrics(y_test, y_pred)

        # Log métricas a MLflow
        if run:
            try:
                self.model_registry.log_metrics(metrics)
                self.model_registry.log_model(model, "model", model_type="sklearn")
            except Exception as e:
                logger.warning(f"Error logueando en MLflow: {e}")

        logger.info(f"Modelo entrenado. Métricas: {metrics}")

        return {
            "model": model,
            "metrics": metrics,
            "feature_names": feature_names,
            "model_name": model_name,
            "task": task,
        }

    def _classification_metrics(self, y_true, y_pred, model, X_test) -> Dict[str, float]:
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        }
        # ROC AUC solo si el modelo tiene predict_proba
        if hasattr(model, "predict_proba"):
            try:
                y_prob = model.predict_proba(X_test)
                if y_prob.shape[1] == 2:
                    metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
                else:
                    metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted"))
            except Exception as e:
                logger.warning(f"No se pudo calcular ROC AUC: {e}")
        return metrics

    def _regression_metrics(self, y_true, y_pred) -> Dict[str, float]:
        mse = float(mean_squared_error(y_true, y_pred))
        return {
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
        }

    @staticmethod
    def save_model(model: BaseEstimator, path: str) -> None:
        """Guarda un modelo entrenado en disco."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)
        logger.info(f"Modelo guardado en: {path}")

    @staticmethod
    def load_model(path: str) -> BaseEstimator:
        """Carga un modelo desde disco."""
        model = joblib.load(path)
        logger.info(f"Modelo cargado desde: {path}")
        return model




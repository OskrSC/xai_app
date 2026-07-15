
"""Explicador SHAP."""
import numpy as np
from sklearn.base import BaseEstimator
from loguru import logger
from core.base_explainer import BaseExplainer
from .explanation import Explanation
from .utils import safe_to_float

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("SHAP no disponible")

# modules/m1/shap.py - Agregar al inicio
def _sample_background(X: np.ndarray, max_samples: int = 100) -> np.ndarray:
    """Reduce el background para SHAP si es muy grande."""
    if X.shape[0] <= max_samples:
        return X
    indices = np.random.choice(X.shape[0], max_samples, replace=False)
    return X[indices]

# Modificar __init__:
class SHAPExplainer(BaseExplainer):
    def __init__(self, model: BaseEstimator, feature_names: list, task: str,
                 X_background: np.ndarray = None, max_background_samples: int = 100):
        super().__init__(model, feature_names, task)
        if not SHAP_AVAILABLE:
            raise RuntimeError("Instala SHAP: pip install shap")
        # 🔧 Aplicar sampling al background
        if X_background is not None and X_background.shape[0] > max_background_samples:
            logger.info(f"Reduciendo background de {X_background.shape[0]} a {max_background_samples} muestras")
            X_background = _sample_background(X_background, max_background_samples)
        self.X_background = X_background
        self.explainer = self._create_explainer()

    def _create_explainer(self):
        model_name = type(self.model).__name__.lower()
        if any(x in model_name for x in ["xgb", "randomforest", "tree", "gradientboosting"]):
            logger.info("SHAP TreeExplainer")
            return shap.TreeExplainer(self.model)
        elif any(x in model_name for x in ["logistic", "linear"]):
            logger.info("SHAP LinearExplainer")
            if self.X_background is not None:
                return shap.LinearExplainer(self.model, self.X_background)
            return shap.LinearExplainer(self.model)
        else:
            logger.warning("SHAP KernelExplainer (lento)")
            if self.X_background is None:
                raise ValueError("KernelExplainer requiere X_background")
            bg = shap.kmeans(self.X_background, 10) if len(self.X_background) > 100 else self.X_background
            return shap.KernelExplainer(self.model.predict, bg)

    def _extract_shap_values(self, shap_values) -> np.ndarray:
        if hasattr(shap_values, "values"):
            return shap_values.values
        if isinstance(shap_values, list):
            return np.mean([np.abs(sv) for sv in shap_values], axis=0)
        return np.array(shap_values)

    def _extract_local_shap(self, shap_values, instance_idx=0):
        if hasattr(shap_values, "values"):
            values = shap_values.values
            if values.ndim == 3:
                instance_vals = values[instance_idx]
                class_importance = np.sum(np.abs(instance_vals), axis=0)
                best_class = np.argmax(class_importance)
                return instance_vals[:, best_class]
            elif values.ndim == 2:
                return values[instance_idx]
            return values.flatten()
        if isinstance(shap_values, list):
            class_importance = [np.sum(np.abs(sv[instance_idx])) for sv in shap_values]
            best_class = np.argmax(class_importance)
            return shap_values[best_class][instance_idx]
        arr = np.array(shap_values)
        return arr[instance_idx] if arr.ndim > 1 else arr

    def explain_global(self, X, **kwargs):
        logger.info(f"SHAP global: {X.shape[0]} instancias")
        raw_shap = self.explainer.shap_values(X)
        shap_agg = self._extract_shap_values(raw_shap)
        if shap_agg.ndim == 1:
            shap_agg = shap_agg.reshape(1, -1)
        elif shap_agg.ndim == 3:
            shap_agg = np.mean(np.abs(shap_agg), axis=2)
        importances = np.mean(np.abs(shap_agg), axis=0)
        min_len = min(len(importances), len(self.feature_names))
        importances = importances[:min_len]
        feature_names = self.feature_names[:min_len]
        feature_importances = {name: float(imp) for name, imp in zip(feature_names, importances)}
        return Explanation(
            method="shap",
            explanation_type="global",
            feature_names=feature_names,
            feature_importances=feature_importances,
            model_name=type(self.model).__name__,
            task=self.task,
            shap_values=raw_shap,
            base_value=safe_to_float(self.explainer.expected_value),
        )

    def explain_local(self, X, instance_index=0, **kwargs):
        if instance_index >= X.shape[0]:
            raise IndexError("Índice fuera de rango")
        logger.info(f"SHAP local instancia {instance_index}")
        instance = X[instance_index:instance_index+1]
        raw_shap = self.explainer.shap_values(instance)
        shap_inst = self._extract_local_shap(raw_shap, 0)
        shap_inst = np.asarray(shap_inst, dtype=float).flatten()
        min_len = min(len(shap_inst), len(self.feature_names))
        shap_inst = shap_inst[:min_len]
        feature_names = self.feature_names[:min_len]
        local_explanation = {name: float(val) for name, val in zip(feature_names, shap_inst)}
        pred = self.model.predict(instance)[0]
        confidence = None
        if hasattr(self.model, "predict_proba"):
            confidence = float(max(self.model.predict_proba(instance)[0]))
        return Explanation(
            method="shap",
            explanation_type="local",
            feature_names=feature_names,
            local_explanation=local_explanation,
            model_name=type(self.model).__name__,
            task=self.task,
            instance_index=instance_index,
            prediction=int(pred) if hasattr(pred, "__int__") else pred,
            confidence=confidence,
            shap_values=shap_inst,
            base_value=safe_to_float(self.explainer.expected_value),
        )

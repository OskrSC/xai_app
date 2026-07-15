
"""Punto de entrada para explicadores."""
from .shap import SHAPExplainer
from .lime import LIMEExplainer
from .eli5 import ELI5Explainer
from .explanation import Explanation
from .utils import safe_to_float
from .shap import SHAP_AVAILABLE
from .lime import LIME_AVAILABLE
from .eli5 import ELI5_AVAILABLE

class ExplainerFactory:
    @staticmethod
    def create(method, model, feature_names, task, training_data=None, X_val=None, y_val=None):
        if method == "auto":
            method = ExplainerFactory._select_best_method(model)
        if method == "shap":
            return SHAPExplainer(model, feature_names, task, training_data)
        elif method == "lime":
            if training_data is None:
                raise ValueError("LIME necesita training_data")
            return LIMEExplainer(model, feature_names, task, training_data)
        elif method == "eli5":
            return ELI5Explainer(model, feature_names, task, X_val, y_val)
        else:
            raise ValueError(f"Método no soportado: {method}")

    @staticmethod
    def _select_best_method(model):
        name = type(model).__name__.lower()
        if any(x in name for x in ["xgb", "randomforest", "tree", "gradientboosting"]):
            return "shap"
        elif any(x in name for x in ["logistic", "linear"]):
            return "shap"
        return "lime"

    @staticmethod
    def available_methods():
        return {"shap": SHAP_AVAILABLE, "lime": LIME_AVAILABLE, "eli5": ELI5_AVAILABLE}

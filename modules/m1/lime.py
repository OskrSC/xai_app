
"""Explicador LIME."""
import numpy as np
from sklearn.base import BaseEstimator
from loguru import logger
from core.base_explainer import BaseExplainer
from .explanation import Explanation

try:
    import lime
    import lime.lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    logger.warning("LIME no disponible")

class LIMEExplainer(BaseExplainer):
    def __init__(self, model: BaseEstimator, feature_names: list, task: str,
                 training_data: np.ndarray):
        super().__init__(model, feature_names, task)
        if not LIME_AVAILABLE:
            raise RuntimeError("Instala LIME: pip install lime")
        self.explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=training_data,
            feature_names=feature_names,
            class_names=["0", "1"] if task == "classification" else None,
            mode="classification" if task == "classification" else "regression",
            discretize_continuous=True,
        )

    def _match_feature_name(self, lime_feature: str):
        if lime_feature in self.feature_names:
            return lime_feature
        for name in self.feature_names:
            if lime_feature.startswith(name):
                return name
        for name in self.feature_names:
            if name in lime_feature:
                return name
        words = lime_feature.split()
        for i in range(len(words), 0, -1):
            candidate = " ".join(words[:i])
            if candidate in self.feature_names:
                return candidate
        return None

    def _parse_lime_explanation(self, exp_list: list):
        result = {}
        for item in exp_list:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                continue
            feature_desc, weight = item
            try:
                weight = float(weight)
            except (TypeError, ValueError):
                continue
            name = self._match_feature_name(str(feature_desc))
            if name:
                result[name] = result.get(name, 0.0) + weight
        return result

    def explain_global(self, X, n_samples=100, **kwargs):
        logger.info(f"LIME global: {n_samples} muestras")
        sample_size = min(n_samples, X.shape[0])
        indices = np.random.choice(X.shape[0], sample_size, replace=False)
        all_exps = {name: [] for name in self.feature_names}
        for idx in indices:
            try:
                exp = self.explainer.explain_instance(
                    X[idx],
                    self.model.predict_proba if self.task == "classification" else self.model.predict,
                    top_labels=1,
                    num_features=len(self.feature_names),
                )
                if self.task == "classification":
                    pred_class = int(np.argmax(self.model.predict_proba(X[idx:idx+1])[0]))
                    exp_list = exp.as_list(label=pred_class)
                else:
                    exp_list = exp.as_list()
                parsed = self._parse_lime_explanation(exp_list)
                for name, w in parsed.items():
                    all_exps[name].append(abs(w))
            except Exception as e:
                logger.warning(f"LIME error en instancia {idx}: {e}")
        importances = {name: float(np.mean(vals)) if vals else 0.0 for name, vals in all_exps.items()}
        return Explanation(
            method="lime",
            explanation_type="global",
            feature_names=self.feature_names,
            feature_importances=importances,
            model_name=type(self.model).__name__,
            task=self.task,
        )

    def explain_local(self, X, instance_index=0, **kwargs):
        if instance_index >= X.shape[0]:
            raise IndexError("Índice fuera de rango")
        logger.info(f"LIME local instancia {instance_index}")
        instance = X[instance_index]
        predict_fn = self.model.predict_proba if self.task == "classification" else self.model.predict
        exp = self.explainer.explain_instance(instance, predict_fn, top_labels=1,
                                              num_features=len(self.feature_names))
        if self.task == "classification":
            pred_proba = self.model.predict_proba(instance.reshape(1, -1))[0]
            pred_class = int(np.argmax(pred_proba))
            exp_list = exp.as_list(label=pred_class)
            confidence = float(max(pred_proba))
            prediction = pred_class
        else:
            exp_list = exp.as_list()
            prediction = float(self.model.predict(instance.reshape(1, -1))[0])
            confidence = None
        local_explanation = self._parse_lime_explanation(exp_list)
        return Explanation(
            method="lime",
            explanation_type="local",
            feature_names=self.feature_names,
            local_explanation=local_explanation,
            model_name=type(self.model).__name__,
            task=self.task,
            instance_index=instance_index,
            prediction=prediction,
            confidence=confidence,
        )

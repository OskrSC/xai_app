
"""Explicador ELI5."""
import numpy as np
from sklearn.base import BaseEstimator
from loguru import logger
from core.base_explainer import BaseExplainer
from .explanation import Explanation

try:
    import eli5
    from eli5.sklearn import PermutationImportance
    ELI5_AVAILABLE = True
except ImportError:
    ELI5_AVAILABLE = False
    logger.warning("ELI5 no disponible")

class ELI5Explainer(BaseExplainer):
    def __init__(self, model: BaseEstimator, feature_names: list, task: str,
                 X_val=None, y_val=None):
        super().__init__(model, feature_names, task)
        if not ELI5_AVAILABLE:
            raise RuntimeError("Instala ELI5: pip install eli5")
        self.X_val = X_val
        self.y_val = y_val

    def explain_global(self, X, **kwargs):
        logger.info("ELI5 Permutation Importance")
        X_val = self.X_val if self.X_val is not None else X
        y_val = self.y_val
        if y_val is None:
            raise ValueError("Se necesita y_val para Permutation Importance")
        perm = PermutationImportance(
            self.model, random_state=42, n_iter=10,
            scoring="accuracy" if self.task == "classification" else "r2"
        ).fit(X_val, y_val)
        importances = perm.feature_importances_
        feature_importances = dict(zip(self.feature_names, importances.tolist()))
        return Explanation(
            method="eli5",
            explanation_type="global",
            feature_names=self.feature_names,
            feature_importances=feature_importances,
            model_name=type(self.model).__name__,
            task=self.task,
        )

    def explain_local(self, X, instance_index=0, **kwargs):
        logger.info(f"ELI5 local instancia {instance_index}")
        instance = X[instance_index:instance_index+1]
        exp = eli5.explain_prediction(
            self.model, instance[0],
            feature_names=self.feature_names,
            top=len(self.feature_names),
        )
        local_explanation = {}
        if hasattr(exp, "targets") and exp.targets:
            for target in exp.targets:
                if hasattr(target, "feature_weights"):
                    fw = target.feature_weights
                    if hasattr(fw, "pos") and hasattr(fw, "neg"):
                        for item in list(fw.pos) + list(fw.neg):
                            if hasattr(item, "feature") and hasattr(item, "weight"):
                                local_explanation[item.feature] = item.weight
        elif hasattr(exp, "feature_weights"):
            fw = exp.feature_weights
            if hasattr(fw, "pos") and hasattr(fw, "neg"):
                for item in list(fw.pos) + list(fw.neg):
                    if hasattr(item, "feature") and hasattr(item, "weight"):
                        local_explanation[item.feature] = item.weight
        pred = self.model.predict(instance)[0]
        confidence = None
        if hasattr(self.model, "predict_proba"):
            confidence = float(max(self.model.predict_proba(instance)[0]))
        return Explanation(
            method="eli5",
            explanation_type="local",
            feature_names=self.feature_names,
            local_explanation=local_explanation,
            model_name=type(self.model).__name__,
            task=self.task,
            instance_index=instance_index,
            prediction=pred,
            confidence=confidence,
        )

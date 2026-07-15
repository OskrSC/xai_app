"""Estructura de explicación."""
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Literal
import numpy as np

@dataclass
class Explanation:
    method: Literal["shap", "lime", "eli5"]
    explanation_type: Literal["global", "local"]
    feature_names: List[str]
    feature_importances: Optional[Dict[str, float]] = None
    local_explanation: Optional[Dict[str, float]] = None
    model_name: str = ""
    task: str = ""
    instance_index: Optional[int] = None
    prediction: Optional[Any] = None
    confidence: Optional[float] = None
    shap_values: Optional[np.ndarray] = None
    base_value: Optional[float] = None
    visualization_data: Optional[Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convierte a diccionario serializable."""
        return {
            "method": self.method,
            "explanation_type": self.explanation_type,
            "feature_names": self.feature_names,
            "feature_importances": self.feature_importances,
            "local_explanation": self.local_explanation,
            "model_name": self.model_name,
            "task": self.task,
            "instance_index": self.instance_index,
            "prediction": self.prediction,
            "confidence": self.confidence,
            "base_value": self.base_value,
        }

    def top_features(self, n: int = 10, ascending: bool = False) -> List[tuple]:
        """Retorna top N features por importancia."""
        if self.explanation_type == "global" and self.feature_importances:
            items = []
            for k, v in self.feature_importances.items():
                try:
                    items.append((k, float(v)))
                except (TypeError, ValueError):
                    continue
        elif self.explanation_type == "local" and self.local_explanation:
            items = []
            for k, v in self.local_explanation.items():
                try:
                    if isinstance(v, (list, np.ndarray)):
                        v = float(np.asarray(v).flatten()[0])
                    else:
                        v = float(v)
                    items.append((k, abs(v)))
                except (TypeError, ValueError, IndexError):
                    continue
        else:
            return []
        return sorted(items, key=lambda x: x[1], reverse=not ascending)[:n]
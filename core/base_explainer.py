
"""Clase base para explicadores."""
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
import numpy as np
from sklearn.base import BaseEstimator

class BaseExplainer(ABC):
    def __init__(self, model: BaseEstimator, feature_names: List[str], task: str):
        self.model = model
        self.feature_names = feature_names
        self.task = task

    @abstractmethod
    def explain_global(self, X: np.ndarray, **kwargs) -> "Explanation":
        pass

    @abstractmethod
    def explain_local(self, X: np.ndarray, instance_index: int = 0, **kwargs) -> "Explanation":
        pass

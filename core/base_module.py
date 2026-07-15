
"""Interfaz común para todos los módulos."""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional

class BaseModule(ABC):
    @property
    @abstractmethod
    def module_id(self) -> str:
        pass

    @property
    @abstractmethod
    def module_name(self) -> str:
        pass

    @abstractmethod
    def train(self, dataset: str, model: str, **kwargs) -> Dict[str, Any]:
        pass

    @abstractmethod
    def explain(self, dataset: str, model: str, methods: list, **kwargs) -> Dict[str, Any]:
        pass

    @abstractmethod
    def narrate(self, dataset: str, model: str, level: str = "full", **kwargs) -> Dict[str, Any]:
        pass

    def get_available_datasets(self) -> list:
        return []

    def get_available_models(self) -> list:
        return []

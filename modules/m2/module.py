"""Implementación del módulo m2 usando BaseModule."""
from typing import Dict, Any, Optional
from loguru import logger
from core.base_module import BaseModule
from .services import XAIVisionService

class XAIVisionModule(BaseModule):
    @property
    def module_id(self) -> str:
        return "m2"

    @property
    def module_name(self) -> str:
        return "XAI Vision"

    def __init__(self):
        self.service = XAIVisionService()

    def train(self, dataset: str, model: str, **kwargs) -> Dict[str, Any]:
        return self.service.train(dataset, model, **kwargs)

    def explain(self, dataset: str, model: str, methods: list, **kwargs) -> Dict[str, Any]:
        return self.service.explain(dataset, model, methods, **kwargs)

    def narrate(self, dataset: str, model: str, level: str = "full", **kwargs) -> Dict[str, Any]:
        return self.service.narrate(dataset, model, level, **kwargs)

    def get_available_datasets(self) -> list:
        from .config import XAIVisionConfig
        return list(XAIVisionConfig.DATASETS.keys())

    def get_available_models(self) -> list:
        from .config import XAIVisionConfig
        return list(XAIVisionConfig.MODELS.keys())

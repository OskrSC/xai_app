
"""Implementación del módulo M1 usando BaseModule."""
from typing import Dict, Any, Optional
from loguru import logger
from core.base_module import BaseModule
from modules.m1.services import M1Service

class M1Module(BaseModule):
    @property
    def module_id(self) -> str:
        return "m1"

    @property
    def module_name(self) -> str:
        return "XAI Business"

    def __init__(self):
        self.service = M1Service()

    def train(self, dataset: str, model: str, **kwargs) -> Dict[str, Any]:
        return self.service.run_full_pipeline(dataset, model)

    def explain(self, dataset: str, model: str, methods: list, **kwargs) -> Dict[str, Any]:
        result = self.service.run_full_pipeline(dataset, model, methods)
        return result["explanations"]

    def narrate(self, dataset: str, model: str, level: str = "full", **kwargs) -> Dict[str, Any]:
        return self.service.narrate_explanations(dataset, model, level)

    def get_available_datasets(self) -> list:
        from modules.m1.config import M1Config
        return list(M1Config.DATASETS.keys())

    def get_available_models(self) -> list:
        from modules.m1.config import M1Config
        return list(M1Config.MODELS.keys())

"""Configuración del módulo m2."""
from dataclasses import dataclass, field
from typing import Dict, List, Literal

@dataclass
class DatasetConfig:
    name: str
    task: Literal["classification", "regression"]
    target_column: str
    categorical_features: List[str] = field(default_factory=list)
    description: str = ""

@dataclass
class ModelConfig:
    name: str
    model_type: str
    hyperparameters: Dict = field(default_factory=dict)
    description: str = ""

class XAIVisionConfig:
    """Configuración central del módulo m2."""

    DATASETS: Dict[str, DatasetConfig] = {
        # Ejemplo:
        # "example_dataset": DatasetConfig(
        #     name="example_dataset",
        #     task="classification",
        #     target_column="target",
        #     description="Dataset de ejemplo"
        # ),
    }

    MODELS: Dict[str, ModelConfig] = {
        # Ejemplo:
        # "example_model": ModelConfig(
        #     name="example_model",
        #     model_type="sklearn",
        #     hyperparameters={},
        #     description="Modelo de ejemplo"
        # ),
    }

    TEST_SIZE = 0.2
    RANDOM_STATE = 42

    @classmethod
    def get_dataset(cls, name: str) -> DatasetConfig:
        if name not in cls.DATASETS:
            raise ValueError(f"Dataset '{name}' no disponible. Opciones: {list(cls.DATASETS.keys())}")
        return cls.DATASETS[name]

    @classmethod
    def get_model(cls, name: str) -> ModelConfig:
        if name not in cls.MODELS:
            raise ValueError(f"Modelo '{name}' no disponible. Opciones: {list(cls.MODELS.keys())}")
        return cls.MODELS[name]

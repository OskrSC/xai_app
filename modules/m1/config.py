"""Configuración específica del Módulo M1: XAI Business."""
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
    model_type: Literal["xgboost", "random_forest", "logistic_regression"]
    hyperparameters: Dict = field(default_factory=dict)
    description: str = ""


class M1Config:
    """Configuración central del módulo M1."""

    # Datasets disponibles
    DATASETS: Dict[str, DatasetConfig] = {
        "breast_cancer": DatasetConfig(
            name="breast_cancer",
            task="classification",
            target_column="target",
            description="Clasificación de tumores (maligno/benigno). 30 features numéricas.",
        ),
        # modules/m1/config.py
        "adult_income": DatasetConfig(
            name="adult_income",
            task="classification",
            target_column="income",
            categorical_features=[
                "workclass", "education", "marital-status", "occupation",
                "relationship", "race", "sex", "native-country"
            ],  # usar guiones
            description="Predicción de ingreso >50K. Features mixtas (numéricas + categóricas).",
        ),
        "california_housing": DatasetConfig(
            name="california_housing",
            task="regression",
            target_column="median_house_value",
            description="Predicción de valor mediano de viviendas en California. 8 features numéricas.",
        ),
    }

    # Modelos disponibles
    MODELS: Dict[str, ModelConfig] = {
        "xgboost": ModelConfig(
            name="xgboost",
            model_type="xgboost",
            hyperparameters={
                "n_estimators": 100,
                "max_depth": 5,
                "learning_rate": 0.1,
                "random_state": 42,
            },
            description="XGBoost - Gradient boosting de alto rendimiento.",
        ),
        "random_forest": ModelConfig(
            name="random_forest",
            model_type="random_forest",
            hyperparameters={
                "n_estimators": 100,
                "max_depth": 10,
                "random_state": 42,
                "n_jobs": -1,
            },
            description="Random Forest - Ensemble de árboles de decisión.",
        ),
        "logistic_regression": ModelConfig(
            name="logistic_regression",
            model_type="logistic_regression",
            hyperparameters={
                "C": 1.0,
                "max_iter": 1000,
                "random_state": 42,
            },
            description="Regresión Logística - Modelo lineal interpretable.",
        ),
    }

    # Configuración de train/test split
    TEST_SIZE = 0.2
    RANDOM_STATE = 42

    # Métricas por tipo de tarea
    CLASSIFICATION_METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    REGRESSION_METRICS = ["mse", "rmse", "mae", "r2"]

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
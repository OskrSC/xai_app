
"""Configuración global centralizada."""
import os
from pathlib import Path
from typing import Dict, Any
from pydantic_settings import BaseSettings
from pydantic import ConfigDict

class GlobalConfig(BaseSettings):
    BASE_DIR: Path = Path(__file__).parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    MODELS_DIR: Path = DATA_DIR / "models"
    LOGS_DIR: Path = BASE_DIR / "logs"

    DEFAULT_LLM_PROVIDER: str = "openrouter"
    DEFAULT_LLM_MODEL: str = "meta-llama/llama-3.1-8b-instruct"
    LLM_CACHE_TTL: int = 86400
    LLM_TIMEOUT: int = 60

    ACTIVE_MODULES: list = ["m1"]
    DEFAULT_MODEL: str = "xgboost"
    DEFAULT_DATASET: str = "breast_cancer"

    MLFLOW_TRACKING_URI: str = "sqlite:///./data/mlflow.db"

    model_config = ConfigDict(env_file=".env", extra="ignore")

config = GlobalConfig()

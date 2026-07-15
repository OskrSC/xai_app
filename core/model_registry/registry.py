"""Model Registry using MLflow."""
from pathlib import Path
from typing import Any, Dict, List, Optional
import mlflow
from loguru import logger


class ModelRegistry:
    """MLflow-based model registry."""

    def __init__(self, tracking_uri: str = "sqlite:///./data/mlflow.db",
                 artifact_location: str = "./data/mlartifacts"):
        self.tracking_uri = tracking_uri
        self.artifact_location = artifact_location
        Path(artifact_location).mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(tracking_uri)
        logger.info(f"Model registry initialized at {tracking_uri}")

    def start_run(self, run_name: str, module_id: str, tags: Optional[Dict[str, str]] = None):
        tags = tags or {}
        tags["module_id"] = module_id
        return mlflow.start_run(run_name=run_name, tags=tags)

    def log_params(self, params: Dict[str, Any]) -> None:
        mlflow.log_params(params)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        mlflow.log_metrics(metrics, step=step)

    def log_model(self, model: Any, artifact_path: str, model_type: str = "sklearn", **kwargs) -> str:
        if model_type == "sklearn":
            mlflow.sklearn.log_model(model, artifact_path, **kwargs)
        elif model_type == "pytorch":
            mlflow.pytorch.log_model(model, artifact_path, **kwargs)
        return f"runs:/{mlflow.active_run().info.run_id}/{artifact_path}"

    def load_model(self, model_uri: str) -> Any:
        return mlflow.pyfunc.load_model(model_uri)

    def search_runs(self, module_id: Optional[str] = None, limit: int = 10) -> List[Dict]:
        filter_string = f"tags.module_id = '{module_id}'" if module_id else ""
        runs = mlflow.search_runs(filter_string=filter_string, max_results=limit)
        return runs.to_dict("records")


_registry_instance: Optional[ModelRegistry] = None

def get_model_registry() -> ModelRegistry:
    global _registry_instance
    if _registry_instance is None:
        _registry_instance = ModelRegistry()
    return _registry_instance

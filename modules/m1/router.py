"""FastAPI router for Module M1: XAI Business."""
from typing import List
from fastapi import APIRouter, HTTPException, status
from loguru import logger

from modules.m1.config import M1Config
from modules.m1.services import M1Service
from modules.m1.schemas import (
    TrainRequest,
    TrainResponse,
    ExplainRequest,
    ExplainResponse,
    NarrateRequest,
    NarrationResponse,
    CompareModelsRequest,
    CompareModelsResponse,
    DatasetInfo,
    ModelInfo,
    ErrorResponse,
)

router = APIRouter(prefix="/m1", tags=["Module M1: XAI Business"])

# Singleton service instance
_service = M1Service()


@router.get(
    "/datasets",
    response_model=List[DatasetInfo],
    summary="List available datasets",
    description="Returns information about all datasets available in Module M1",
)
async def list_datasets():
    """List all available datasets."""
    datasets = []
    for name, config in M1Config.DATASETS.items():
        datasets.append(
            DatasetInfo(
                name=name,
                task=config.task,
                description=config.description,
            )
        )
    return datasets


@router.get(
    "/models",
    response_model=List[ModelInfo],
    summary="List available models",
    description="Returns information about all ML models available in Module M1",
)
async def list_models():
    """List all available models."""
    models = []
    for name, config in M1Config.MODELS.items():
        models.append(
            ModelInfo(
                name=name,
                model_type=config.model_type,
                description=config.description,
                hyperparameters=config.hyperparameters,
            )
        )
    return models


@router.get(
    "/explainers",
    summary="List available explainer methods",
    description="Returns availability status of SHAP, LIME, and ELI5",
)
async def list_explainers():
    """List available explainer methods and their availability."""
    from modules.m1.explainers import ExplainerFactory
    return ExplainerFactory.available_methods()


@router.post(
    "/train",
    response_model=TrainResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Train a model",
    description="Train a machine learning model on a specified dataset",
)
async def train_model(request: TrainRequest):
    """Train a model on a dataset."""
    try:
        logger.info(f"API: Training {request.model_name} on {request.dataset_name}")
        
        from modules.m1.datasets import DatasetLoader
        from modules.m1.models import ModelTrainer
        
        # Load dataset
        dataset_config = M1Config.get_dataset(request.dataset_name)
        X, y, metadata = DatasetLoader.load(request.dataset_name)
        data = DatasetLoader.preprocess(
            X, y,
            categorical_features=dataset_config.categorical_features,
            test_size=request.test_size,
        )
        
        # Train model
        trainer = ModelTrainer()
        result = trainer.train(
            model_name=request.model_name,
            task=dataset_config.task,
            X_train=data["X_train"].values,
            y_train=data["y_train"],
            X_test=data["X_test"].values,
            y_test=data["y_test"],
            feature_names=data["feature_names"],
        )
        
        return TrainResponse(
            success=True,
            model_name=request.model_name,
            dataset_name=request.dataset_name,
            metrics=result["metrics"],
            data_split={
                "X_train_shape": list(data["X_train"].shape),
                "X_test_shape": list(data["X_test"].shape),
                "feature_names": data["feature_names"],
            },
        )
    
    except Exception as e:
        logger.error(f"Error training model: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.post(
    "/explain",
    response_model=ExplainResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Generate explanations",
    description="Generate SHAP, LIME, and/or ELI5 explanations for a trained model",
)
async def explain_model(request: ExplainRequest):
    """Generate explanations for a model."""
    try:
        logger.info(f"API: Generating explanations for {request.model_name} on {request.dataset_name}")
        
        result = _service.run_full_pipeline(
            dataset_name=request.dataset_name,
            model_name=request.model_name,
            explainer_methods=request.explainer_methods,
        )
        
        # Serialize explanations
        serialized_explanations = {}
        for method, exps in result["explanations"].items():
            if "error" in exps:
                serialized_explanations[method] = {"error": exps["error"]}
                continue
            
            serialized_explanations[method] = {
                "method_used": exps["method_used"],
                "global": {
                    "feature_importances": exps["global"].feature_importances,
                    "top_features": exps["global"].top_features(n=10),
                },
                "local": [
                    {
                        "instance_index": local_exp.instance_index,
                        "prediction": local_exp.prediction,
                        "confidence": local_exp.confidence,
                        "local_explanation": local_exp.local_explanation,
                        "top_features": local_exp.top_features(n=10),
                    }
                    for local_exp in exps.get("local", [])
                ],
            }
        
        return ExplainResponse(
            success=True,
            dataset_name=request.dataset_name,
            model_name=request.model_name,
            metrics=result["model"]["metrics"],
            explanations=serialized_explanations,
        )
    
    except Exception as e:
        logger.error(f"Error generating explanations: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.post(
    "/narrate",
    response_model=NarrationResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Generate LLM narrations",
    description="Generate natural language narrations of explanations using LLM",
)
async def narrate_explanations(request: NarrateRequest):
    """Generate LLM narrations for explanations."""
    try:
        logger.info(f"API: Generating narrations for {request.model_name} on {request.dataset_name}")
        
        result = _service.narrate_explanations(
            dataset_name=request.dataset_name,
            model_name=request.model_name,
            level=request.level,
        )
        
        return NarrationResponse(
            success=True,
            dataset_name=request.dataset_name,
            model_name=request.model_name,
            narrations=result.get("narrations", {}),
            narrator_stats=result.get("narrator_stats", {}),
        )
    
    except Exception as e:
        logger.error(f"Error generating narrations: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.post(
    "/compare",
    response_model=CompareModelsResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Compare models",
    description="Compare multiple models on the same dataset",
)
async def compare_models(request: CompareModelsRequest):
    """Compare multiple models on a dataset."""
    try:
        logger.info(f"API: Comparing models on {request.dataset_name}")
        
        result = _service.compare_models(
            dataset_name=request.dataset_name,
            model_names=request.model_names,
        )
        
        return CompareModelsResponse(
            success=True,
            dataset_name=request.dataset_name,
            comparisons=result["comparisons"],
        )
    
    except Exception as e:
        logger.error(f"Error comparing models: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )
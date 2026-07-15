"""Pydantic schemas for M1 API requests and responses."""
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


# ============ Request Schemas ============

class TrainRequest(BaseModel):
    """Request schema for model training."""
    dataset_name: Literal["breast_cancer", "adult_income", "california_housing"] = Field(
        ..., description="Name of the dataset to use"
    )
    model_name: Literal["xgboost", "random_forest", "logistic_regression"] = Field(
        ..., description="Name of the model to train"
    )
    test_size: float = Field(0.2, ge=0.1, le=0.5, description="Test split size")
    random_state: int = Field(42, description="Random seed")


class ExplainRequest(BaseModel):
    """Request schema for explanations."""
    dataset_name: Literal["breast_cancer", "adult_income", "california_housing"]
    model_name: Literal["xgboost", "random_forest", "logistic_regression"]
    explainer_methods: Optional[List[Literal["shap", "lime", "eli5"]]] = Field(
        None, description="List of explainer methods. If None, uses 'auto'"
    )
    n_local_explanations: int = Field(5, ge=1, le=20, description="Number of local explanations")


class NarrateRequest(BaseModel):
    """Request schema for LLM narration."""
    dataset_name: Literal["breast_cancer", "adult_income", "california_housing"]
    model_name: Literal["xgboost", "random_forest", "logistic_regression"]
    level: Literal["executive", "technical", "full"] = Field(
        "full", description="Narration detail level"
    )
    explainer_methods: Optional[List[Literal["shap", "lime", "eli5"]]] = None


class CompareModelsRequest(BaseModel):
    """Request schema for model comparison."""
    dataset_name: Literal["breast_cancer", "adult_income", "california_housing"]
    model_names: Optional[List[Literal["xgboost", "random_forest", "logistic_regression"]]] = Field(
        None, description="Models to compare. If None, compares all"
    )


# ============ Response Schemas ============

class DatasetInfo(BaseModel):
    """Information about a dataset."""
    name: str
    task: Literal["classification", "regression"]
    description: str
    n_samples: Optional[int] = None
    n_features: Optional[int] = None
    feature_names: Optional[List[str]] = None


class ModelInfo(BaseModel):
    """Information about a model."""
    name: str
    model_type: str
    description: str
    hyperparameters: Dict[str, Any]


class TrainResponse(BaseModel):
    """Response schema for model training."""
    success: bool
    model_name: str
    dataset_name: str
    metrics: Dict[str, float]
    data_split: Dict[str, Any]
    message: str = "Model trained successfully"


class ExplanationSummary(BaseModel):
    """Summary of an explanation."""
    method: str
    explanation_type: Literal["global", "local"]
    top_features: List[Dict[str, Any]]
    prediction: Optional[Any] = None
    confidence: Optional[float] = None


class ExplainResponse(BaseModel):
    """Response schema for explanations."""
    success: bool
    dataset_name: str
    model_name: str
    metrics: Dict[str, float]
    explanations: Dict[str, Any]
    message: str = "Explanations generated successfully"


class NarrationResponse(BaseModel):
    """Response schema for LLM narration."""
    success: bool
    dataset_name: str
    model_name: str
    narrations: Dict[str, Any]
    narrator_stats: Dict[str, Any]
    message: str = "Narrations generated successfully"


class CompareModelsResponse(BaseModel):
    """Response schema for model comparison."""
    success: bool
    dataset_name: str
    comparisons: Dict[str, Dict[str, float]]
    message: str = "Models compared successfully"


class ErrorResponse(BaseModel):
    """Error response schema."""
    success: bool = False
    error: str
    details: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    modules: List[str]
    llm_providers: List[str]
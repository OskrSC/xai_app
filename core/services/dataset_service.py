"""Servicio compartido para manejo de datasets."""
from typing import Tuple, Dict, Any, Optional
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer, fetch_california_housing, fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from loguru import logger


class DatasetService:
    """Servicio unificado para carga y preprocesamiento de datasets."""

    _datasets = {
        "breast_cancer": {
            "loader": load_breast_cancer,
            "task": "classification",
            "description": "Diagnóstico de cáncer de mama",
            "categorical": [],
        },
        "california_housing": {
            "loader": fetch_california_housing,
            "task": "regression",
            "description": "Valor de viviendas en California",
            "categorical": [],
        },
        "adult_income": {
            "loader": lambda: fetch_openml(name="adult", version=2, as_frame=True, parser="auto"),
            "task": "classification",
            "description": "Predicción de ingreso >50K",
            "categorical": ["workclass", "education", "marital_status", "occupation",
                           "relationship", "race", "sex", "native_country"],
        },
    }

    @classmethod
    def list_datasets(cls) -> list:
        return list(cls._datasets.keys())

    @classmethod
    def get_metadata(cls, name: str) -> Dict:
        if name not in cls._datasets:
            raise ValueError(f"Dataset {name} no disponible")
        return cls._datasets[name]

    @classmethod
    def load(cls, name: str) -> Tuple[pd.DataFrame, pd.Series, Dict]:
        """Carga un dataset y devuelve (X, y, metadata)."""
        meta = cls.get_metadata(name)
        try:
            data = meta["loader"]()
            if isinstance(data, tuple) and len(data) == 2:
                X, y = data
                if hasattr(X, "data") and hasattr(X, "target"):
                    X = X.data
                    y = X.target
            elif hasattr(data, "data") and hasattr(data, "target"):
                X = data.data
                y = data.target
            else:
                X, y = data
            X = pd.DataFrame(X)
            y = pd.Series(y)
            metadata = {
                "name": name,
                "task": meta["task"],
                "description": meta["description"],
                "categorical_features": meta["categorical"],
                "feature_names": list(X.columns) if hasattr(X, "columns") else [f"f{i}" for i in range(X.shape[1])],
            }
            return X, y, metadata
        except Exception as e:
            logger.error(f"Error cargando dataset {name}: {e}")
            raise

    @classmethod
    def preprocess(cls, X: pd.DataFrame, y: pd.Series, categorical_features: list = None,
                   test_size: float = 0.2, random_state: int = 42) -> Dict:
        """Preprocesa y divide el dataset."""
        if categorical_features is None:
            categorical_features = []
        numeric_features = [c for c in X.columns if c not in categorical_features]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state,
            stratify=y if y.nunique() < 20 else None,
        )

        transformers = []
        if numeric_features:
            transformers.append(("num", StandardScaler(), numeric_features))
        if categorical_features:
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                                categorical_features))

        preprocessor = ColumnTransformer(transformers=transformers, remainder="passthrough")
        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)

        if categorical_features:
            cat_encoder = preprocessor.named_transformers_["cat"]
            cat_feature_names = cat_encoder.get_feature_names_out(categorical_features)
            feature_names = list(numeric_features) + list(cat_feature_names)
        else:
            feature_names = numeric_features

        return {
            "X_train": pd.DataFrame(X_train_processed, columns=feature_names),
            "X_test": pd.DataFrame(X_test_processed, columns=feature_names),
            "y_train": y_train.values,
            "y_test": y_test.values,
            "preprocessor": preprocessor,
            "feature_names": feature_names,
        }
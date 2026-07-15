"""Carga y preparación de datasets para el módulo M1."""
from typing import Tuple, Dict, Any
import pandas as pd
import numpy as np
from sklearn.datasets import (
    load_breast_cancer,
    fetch_california_housing,
    fetch_openml,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from loguru import logger

from modules.m1.config import M1Config


class DatasetLoader:
    """Cargador unificado de datasets."""

    @staticmethod
    def load(name: str) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
        """Carga un dataset por nombre.

        Returns:
            (X, y, metadata): Features, target, y metadatos del dataset.
        """
        config = M1Config.get_dataset(name)
        logger.info(f"Cargando dataset: {name}")

        if name == "breast_cancer":
            return DatasetLoader._load_breast_cancer()
        elif name == "adult_income":
            return DatasetLoader._load_adult_income()
        elif name == "california_housing":
            return DatasetLoader._load_california_housing()
        else:
            raise ValueError(f"Dataset no soportado: {name}")

    @staticmethod
    def _load_breast_cancer() -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
        data = load_breast_cancer(as_frame=True)
        X = data.data
        y = data.target
        metadata = {
            "name": "breast_cancer",
            "task": "classification",
            "feature_names": list(X.columns),
            "target_names": ["malignant", "benign"],
            "description": "Diagnóstico de cáncer de mama (maligno/benigno)",
        }
        logger.info(f"Breast Cancer cargado: {X.shape[0]} muestras, {X.shape[1]} features")
        return X, y, metadata

    @staticmethod
    @staticmethod
    def _load_adult_income() -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
        try:
            adult = fetch_openml(name="adult", version=2, as_frame=True, parser="auto")
            X = adult.data
            y = (adult.target == ">50K").astype(int)
            actual_cols = X.columns.tolist()
            cfg_categorical = M1Config.DATASETS["adult_income"].categorical_features
            # Mapear nombres: reemplazar '-' por '_'
            actual_categorical = []
            for col in actual_cols:
                base = col.replace('-', '_')
                if base in cfg_categorical or col in cfg_categorical:
                    actual_categorical.append(col)
            if not actual_categorical:
                actual_categorical = [col for col in actual_cols if X[col].dtype == 'object']
            # Actualizar configuracion para que preprocess use los nombres reales
            M1Config.DATASETS["adult_income"].categorical_features = actual_categorical

            metadata = {
                "name": "adult_income",
                "task": "classification",
                "feature_names": actual_cols,
                "categorical_features": actual_categorical,
                "target_names": ["<=50K", ">50K"],
                "description": "Prediccion de ingreso >$50K/a?o",
            }
            return X, y, metadata
        except Exception as e:
            logger.warning(f"Error cargando Adult desde OpenML: {e}. Usando version sintetica.")
            X, y = DatasetLoader._synthetic_adult()
            # ... similar

    @staticmethod
    def _synthetic_adult() -> Tuple[pd.DataFrame, pd.Series]:
        """Dataset sintético similar a Adult para fallback."""
        np.random.seed(42)
        n = 1000
        X = pd.DataFrame({
            "age": np.random.randint(18, 90, n),
            "hours_per_week": np.random.randint(10, 80, n),
            "education_num": np.random.randint(1, 17, n),
            "workclass": np.random.choice(["Private", "Self-emp", "Gov"], n),
            "occupation": np.random.choice(["Tech", "Sales", "Admin", "Service"], n),
            "sex": np.random.choice(["Male", "Female"], n),
        })
        # Target correlacionado con features
        prob = (X["age"] * 0.3 + X["education_num"] * 5 + X["hours_per_week"] * 0.5) / 100
        y = (prob + np.random.normal(0, 0.5, n) > 8).astype(int)
        return X, y

    @staticmethod
    def _load_california_housing() -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
        data = fetch_california_housing(as_frame=True)
        X = data.data
        y = data.target
        metadata = {
            "name": "california_housing",
            "task": "regression",
            "feature_names": list(X.columns),
            "description": "Valor mediano de viviendas en California (en $100k)",
        }
        logger.info(f"California Housing cargado: {X.shape[0]} muestras, {X.shape[1]} features")
        return X, y, metadata

    @staticmethod
    def preprocess(
        X: pd.DataFrame,
        y: pd.Series,
        categorical_features: list = None,
        test_size: float = None,
    ) -> Dict[str, Any]:
        """Preprocesa y divide el dataset en train/test con escalado."""
        test_size = test_size or M1Config.TEST_SIZE
        categorical_features = categorical_features or []
        numeric_features = [c for c in X.columns if c not in categorical_features]

        # Dividir
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=M1Config.RANDOM_STATE,
            stratify=y if y.nunique() < 20 else None,
        )

        # Preprocesamiento
        transformers = []
        if numeric_features:
            transformers.append(("num", StandardScaler(), numeric_features))
        if categorical_features:
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                                categorical_features))

        preprocessor = ColumnTransformer(transformers=transformers, remainder="passthrough")
        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)

        # Nombres de features después de one-hot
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
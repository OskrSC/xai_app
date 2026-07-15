"""Tests unitarios para explicadores del módulo M1."""
import pytest
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from modules.m1_xai_business.explainers import (
    SHAPExplainer,
    LIMEExplainer,
    ELI5Explainer,
    ExplainerFactory,
    Explanation,
    SHAP_AVAILABLE,
    LIME_AVAILABLE,
    ELI5_AVAILABLE,
)


@pytest.fixture
def binary_data():
    """Dataset binario para tests."""
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    return X_train, X_test, y_train, y_test, feature_names


@pytest.fixture
def rf_model(binary_data):
    """Random Forest entrenado."""
    X_train, X_test, y_train, y_test, _ = binary_data
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)
    return model


@pytest.fixture
def lr_model(binary_data):
    """Logistic Regression entrenado."""
    X_train, X_test, y_train, y_test, _ = binary_data
    model = LogisticRegression(max_iter=5000, random_state=42, solver="lbfgs")
    model.fit(X_train, y_train)
    return model


class TestExplanation:
    def test_explanation_creation(self):
        exp = Explanation(
            method="shap",
            explanation_type="global",
            feature_names=["a", "b", "c"],
            feature_importances={"a": 0.5, "b": 0.3, "c": 0.2},
        )
        assert exp.method == "shap"
        assert exp.explanation_type == "global"

    def test_top_features(self):
        exp = Explanation(
            method="shap",
            explanation_type="global",
            feature_names=["a", "b", "c"],
            feature_importances={"a": 0.5, "b": 0.3, "c": 0.2},
        )
        top = exp.top_features(n=2)
        assert len(top) == 2
        assert top[0][0] == "a"
        assert top[1][0] == "b"

    def test_to_dict(self):
        exp = Explanation(
            method="lime",
            explanation_type="local",
            feature_names=["x", "y"],
            local_explanation={"x": 0.1, "y": -0.2},
        )
        d = exp.to_dict()
        assert d["method"] == "lime"
        assert d["local_explanation"]["x"] == 0.1


class TestExplainerFactory:
    def test_available_methods(self):
        methods = ExplainerFactory.available_methods()
        assert "shap" in methods
        assert "lime" in methods
        assert "eli5" in methods

    def test_auto_selection_tree_model(self, rf_model):
        method = ExplainerFactory._select_best_method(rf_model)
        assert method == "shap"

    def test_auto_selection_linear_model(self, lr_model):
        method = ExplainerFactory._select_best_method(lr_model)
        assert method == "shap"


@pytest.mark.skipif(not SHAP_AVAILABLE, reason="SHAP no disponible")
class TestSHAPExplainer:
    def test_global_explanation(self, rf_model, binary_data):
        X_train, X_test, _, _, feature_names = binary_data
        explainer = SHAPExplainer(rf_model, feature_names, "classification", X_train)
        exp = explainer.explain_global(X_test)

        assert exp.method == "shap"
        assert exp.explanation_type == "global"
        assert exp.feature_importances is not None
        assert len(exp.feature_importances) == len(feature_names)

    def test_local_explanation(self, rf_model, binary_data):
        X_train, X_test, _, _, feature_names = binary_data
        explainer = SHAPExplainer(rf_model, feature_names, "classification", X_train)
        exp = explainer.explain_local(X_test, instance_index=0)

        assert exp.method == "shap"
        assert exp.explanation_type == "local"
        assert exp.local_explanation is not None
        assert exp.instance_index == 0
        assert exp.prediction is not None

    def test_invalid_instance_index(self, rf_model, binary_data):
        X_train, X_test, _, _, feature_names = binary_data
        explainer = SHAPExplainer(rf_model, feature_names, "classification", X_train)
        with pytest.raises(IndexError):
            explainer.explain_local(X_test, instance_index=9999)


@pytest.mark.skipif(not LIME_AVAILABLE, reason="LIME no disponible")
class TestLIMEExplainer:
    def test_local_explanation(self, rf_model, binary_data):
        X_train, X_test, _, _, feature_names = binary_data
        explainer = LIMEExplainer(rf_model, feature_names, "classification", X_train)
        exp = explainer.explain_local(X_test, instance_index=0)

        assert exp.method == "lime"
        assert exp.explanation_type == "local"
        assert exp.local_explanation is not None

    def test_requires_training_data(self, rf_model, binary_data):
        _, _, _, _, feature_names = binary_data
        with pytest.raises(TypeError):
            LIMEExplainer(rf_model, feature_names, "classification")


@pytest.mark.skipif(not ELI5_AVAILABLE, reason="ELI5 no disponible")
class TestELI5Explainer:
    def test_global_explanation(self, rf_model, binary_data):
        X_train, X_test, y_train, y_test, feature_names = binary_data
        explainer = ELI5Explainer(rf_model, feature_names, "classification", X_test, y_test)
        exp = explainer.explain_global(X_test)

        assert exp.method == "eli5"
        assert exp.explanation_type == "global"
        assert exp.feature_importances is not None
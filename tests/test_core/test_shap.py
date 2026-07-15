
"""Tests para SHAPExplainer."""
import pytest
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from modules.m1.shap import SHAPExplainer

@pytest.fixture
def small_data():
    X = np.random.rand(50, 5)
    y = np.random.randint(0, 2, 50)
    return X, y

def test_shap_global(small_data):
    X, y = small_data
    model = RandomForestClassifier(n_estimators=5, random_state=42)
    model.fit(X, y)
    explainer = SHAPExplainer(model, [f"f{i}" for i in range(5)], "classification", X)
    exp = explainer.explain_global(X)
    assert exp.feature_importances is not None
    assert len(exp.feature_importances) == 5

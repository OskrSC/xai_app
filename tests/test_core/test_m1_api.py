"""Tests for M1 API endpoints."""
import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture
def client():
    """Test client for FastAPI app."""
    return TestClient(app)


class TestHealthEndpoint:
    def test_health(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "llm_providers" in data


class TestM1DatasetsEndpoint:
    def test_list_datasets(self, client):
        response = client.get("/m1/datasets")
        assert response.status_code == 200
        datasets = response.json()
        assert len(datasets) == 3
        assert any(ds["name"] == "breast_cancer" for ds in datasets)


class TestM1ModelsEndpoint:
    def test_list_models(self, client):
        response = client.get("/m1/models")
        assert response.status_code == 200
        models = response.json()
        assert len(models) == 3
        assert any(m["name"] == "xgboost" for m in models)


class TestM1ExplainersEndpoint:
    def test_list_explainers(self, client):
        response = client.get("/m1/explainers")
        assert response.status_code == 200
        explainers = response.json()
        assert "shap" in explainers
        assert "lime" in explainers
        assert "eli5" in explainers


class TestM1TrainEndpoint:
    def test_train_model(self, client):
        payload = {
            "dataset_name": "breast_cancer",
            "model_name": "xgboost",
            "test_size": 0.2,
        }
        response = client.post("/m1/train", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "metrics" in data
        assert "accuracy" in data["metrics"]


class TestM1ExplainEndpoint:
    def test_explain_model(self, client):
        payload = {
            "dataset_name": "breast_cancer",
            "model_name": "xgboost",
            "explainer_methods": ["shap"],
            "n_local_explanations": 3,
        }
        response = client.post("/m1/explain", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "explanations" in data


class TestM1NarrateEndpoint:
    def test_narrate_explanations(self, client):
        payload = {
            "dataset_name": "breast_cancer",
            "model_name": "xgboost",
            "level": "executive",
            "explainer_methods": ["shap"],
        }
        response = client.post("/m1/narrate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "narrations" in data


class TestM1CompareEndpoint:
    def test_compare_models(self, client):
        payload = {
            "dataset_name": "breast_cancer",
            "model_names": ["xgboost", "random_forest"],
        }
        response = client.post("/m1/compare", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "comparisons" in data
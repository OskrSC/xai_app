"""Test script for M1 API endpoints."""
import requests
from loguru import logger


BASE_URL = "http://localhost:8000"


def test_health():
    """Test health endpoint."""
    logger.info("Testing /health endpoint...")
    response = requests.get(f"{BASE_URL}/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    logger.info(f"✅ Health: {data}")


def test_list_datasets():
    """Test list datasets endpoint."""
    logger.info("\nTesting /m1/datasets endpoint...")
    response = requests.get(f"{BASE_URL}/m1/datasets")
    assert response.status_code == 200
    datasets = response.json()
    logger.info(f"✅ Datasets: {len(datasets)} available")
    for ds in datasets:
        logger.info(f"  - {ds['name']}: {ds['task']}")


def test_list_models():
    """Test list models endpoint."""
    logger.info("\nTesting /m1/models endpoint...")
    response = requests.get(f"{BASE_URL}/m1/models")
    assert response.status_code == 200
    models = response.json()
    logger.info(f"✅ Models: {len(models)} available")
    for model in models:
        logger.info(f"  - {model['name']}: {model['model_type']}")


def test_list_explainers():
    """Test list explainers endpoint."""
    logger.info("\nTesting /m1/explainers endpoint...")
    response = requests.get(f"{BASE_URL}/m1/explainers")
    assert response.status_code == 200
    explainers = response.json()
    logger.info(f"✅ Explainers: {explainers}")


def test_train_model():
    """Test train model endpoint."""
    logger.info("\nTesting /m1/train endpoint...")
    payload = {
        "dataset_name": "breast_cancer",
        "model_name": "xgboost",
        "test_size": 0.2,
    }
    response = requests.post(f"{BASE_URL}/m1/train", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    logger.info(f"✅ Train: accuracy={data['metrics']['accuracy']:.4f}")


def test_explain_model():
    """Test explain model endpoint."""
    logger.info("\nTesting /m1/explain endpoint...")
    payload = {
        "dataset_name": "breast_cancer",
        "model_name": "xgboost",
        "explainer_methods": ["shap"],
        "n_local_explanations": 3,
    }
    response = requests.post(f"{BASE_URL}/m1/explain", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    logger.info(f"✅ Explain: {len(data['explanations'])} methods")
    
    for method, exps in data["explanations"].items():
        if "error" in exps:
            logger.warning(f"  {method}: ERROR - {exps['error']}")
        else:
            top_features = exps["global"]["top_features"][:3]
            logger.info(f"  {method}: top features = {[f[0] for f in top_features]}")


def test_narrate_explanations():
    """Test narrate endpoint."""
    logger.info("\nTesting /m1/narrate endpoint...")
    payload = {
        "dataset_name": "breast_cancer",
        "model_name": "xgboost",
        "level": "executive",
        "explainer_methods": ["shap"],
    }
    response = requests.post(f"{BASE_URL}/m1/narrate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    logger.info(f"✅ Narrate: {len(data['narrations'])} narrations generated")
    logger.info(f"  Stats: {data['narrator_stats']}")


def test_compare_models():
    """Test compare models endpoint."""
    logger.info("\nTesting /m1/compare endpoint...")
    payload = {
        "dataset_name": "breast_cancer",
        "model_names": ["xgboost", "random_forest"],
    }
    response = requests.post(f"{BASE_URL}/m1/compare", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    logger.info(f"✅ Compare: {len(data['comparisons'])} models compared")
    for model, metrics in data["comparisons"].items():
        if "error" in metrics:
            logger.warning(f"  {model}: ERROR")
        else:
            logger.info(f"  {model}: accuracy={metrics['accuracy']:.4f}")


def main():
    """Run all API tests."""
    logger.info("=" * 60)
    logger.info("Testing M1 API Endpoints")
    logger.info("=" * 60)
    
    try:
        test_health()
        test_list_datasets()
        test_list_models()
        test_list_explainers()
        test_train_model()
        test_explain_model()
        test_narrate_explanations()
        test_compare_models()
        
        logger.info("\n" + "=" * 60)
        logger.info("✅ All API tests passed!")
        logger.info("=" * 60)
    
    except requests.exceptions.ConnectionError:
        logger.error("❌ Cannot connect to API. Make sure it's running:")
        logger.error("   uvicorn api.main:app --reload")
    except AssertionError as e:
        logger.error(f"❌ Test failed: {e}")
    except Exception as e:
        logger.error(f"❌ Unexpected error: {e}")


if __name__ == "__main__":
    main()
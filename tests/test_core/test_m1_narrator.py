"""Tests unitarios para el narrador LLM del módulo M1."""
import pytest
from unittest.mock import Mock, patch
import json

from modules.m1_xai_business.explainers import Explanation
from modules.m1_xai_business.llm_narrator import Narrator
from modules.m1_xai_business.prompts import PromptContext, PromptTemplates, StaticFallback


@pytest.fixture
def sample_global_explanation():
    return Explanation(
        method="shap",
        explanation_type="global",
        feature_names=["feat_a", "feat_b", "feat_c"],
        feature_importances={"feat_a": 0.5, "feat_b": 0.3, "feat_c": 0.2},
        model_name="XGBClassifier",
        task="classification",
    )


@pytest.fixture
def sample_local_explanation():
    return Explanation(
        method="shap",
        explanation_type="local",
        feature_names=["feat_a", "feat_b", "feat_c"],
        local_explanation={"feat_a": 0.8, "feat_b": -0.3, "feat_c": 0.1},
        model_name="XGBClassifier",
        task="classification",
        instance_index=0,
        prediction=1,
        confidence=0.95,
        base_value=0.5,
    )


@pytest.fixture
def sample_metadata():
    return {
        "dataset": {"name": "test_dataset", "description": "Test dataset"},
        "model": {
            "name": "xgboost",
            "type": "XGBClassifier",
            "metrics": {"accuracy": 0.95, "f1": 0.94},
        },
    }


class TestPromptTemplates:
    def test_global_prompt_generation(self, sample_global_explanation, sample_metadata):
        context = PromptContext(
            dataset_name="test",
            dataset_description="Test",
            model_name="XGB",
            model_type="XGBClassifier",
            task="classification",
            metrics={"accuracy": 0.95},
            method="shap",
            explanation_type="global",
            top_features=[("a", 0.5), ("b", 0.3)],
            feature_names=["a", "b"],
        )
        prompt = PromptTemplates.global_explanation(context)
        assert "SHAP" in prompt
        assert "test" in prompt
        assert "executive_summary" in prompt

    def test_local_prompt_generation(self, sample_local_explanation):
        context = PromptContext(
            dataset_name="test",
            dataset_description="Test",
            model_name="XGB",
            model_type="XGBClassifier",
            task="classification",
            metrics={"accuracy": 0.95},
            method="shap",
            explanation_type="local",
            top_features=[("a", 0.8), ("b", -0.3)],
            feature_names=["a", "b"],
            prediction=1,
            confidence=0.95,
            instance_index=0,
            base_value=0.5,
        )
        prompt = PromptTemplates.local_explanation(context)
        assert "Instancia" in prompt or "instance" in prompt.lower()
        assert "0.95" in prompt or "95.0%" in prompt


class TestStaticFallback:
    def test_global_fallback(self, sample_global_explanation, sample_metadata):
        context = PromptContext(
            dataset_name="test",
            dataset_description="Test",
            model_name="XGB",
            model_type="XGBClassifier",
            task="classification",
            metrics={"accuracy": 0.95},
            method="shap",
            explanation_type="global",
            top_features=[("a", 0.5), ("b", 0.3)],
            feature_names=["a", "b"],
        )
        narration = StaticFallback.global_narration(context)
        assert "executive_summary" in narration
        assert "technical_explanation" in narration
        assert "key_insights" in narration
        assert "_fallback_used" in narration
        assert narration["_fallback_used"] is True

    def test_local_fallback(self, sample_local_explanation):
        context = PromptContext(
            dataset_name="test",
            dataset_description="Test",
            model_name="XGB",
            model_type="XGBClassifier",
            task="classification",
            metrics={"accuracy": 0.95},
            method="shap",
            explanation_type="local",
            top_features=[("a", 0.8), ("b", -0.3)],
            feature_names=["a", "b"],
            prediction=1,
            confidence=0.95,
            instance_index=0,
            base_value=0.5,
        )
        narration = StaticFallback.local_narration(context)
        assert "executive_summary" in narration
        assert "1" in narration["executive_summary"]  # Predicción


class TestNarrator:
    def test_narrator_initialization(self):
        narrator = Narrator()
        assert narrator.module_id == "m1_xai_business"
        assert narrator.use_fallback is True

    def test_narrator_with_fallback_global(self, sample_global_explanation, sample_metadata):
        """Test narrador con fallback estático (sin API key)."""
        narrator = Narrator()
        
        # Mock del LLM gateway para forzar fallback
        with patch.object(narrator.llm_gateway, 'complete', side_effect=Exception("No API key")):
            narration = narrator.narrate(
                explanation=sample_global_explanation,
                dataset_metadata=sample_metadata["dataset"],
                model_metadata=sample_metadata["model"],
            )
        
        assert "executive_summary" in narration
        assert "metadata" in narration
        assert narration["metadata"]["method"] == "shap"

    def test_narrator_with_fallback_local(self, sample_local_explanation, sample_metadata):
        """Test narrador local con fallback."""
        narrator = Narrator()
        
        with patch.object(narrator.llm_gateway, 'complete', side_effect=Exception("No API key")):
            narration = narrator.narrate(
                explanation=sample_local_explanation,
                dataset_metadata=sample_metadata["dataset"],
                model_metadata=sample_metadata["model"],
            )
        
        assert "executive_summary" in narration
        assert narration["metadata"]["explanation_type"] == "local"

    def test_narrator_level_filtering(self, sample_global_explanation, sample_metadata):
        """Test filtrado por nivel."""
        narrator = Narrator()
        
        with patch.object(narrator.llm_gateway, 'complete', side_effect=Exception("No API key")):
            # Nivel ejecutivo
            exec_narration = narrator.narrate(
                explanation=sample_global_explanation,
                dataset_metadata=sample_metadata["dataset"],
                model_metadata=sample_metadata["model"],
                level="executive",
            )
            assert "executive_summary" in exec_narration
            assert "technical_explanation" not in exec_narration

            # Nivel técnico
            tech_narration = narrator.narrate(
                explanation=sample_global_explanation,
                dataset_metadata=sample_metadata["dataset"],
                model_metadata=sample_metadata["model"],
                level="technical",
            )
            assert "technical_explanation" in tech_narration
            assert "executive_summary" not in tech_narration

    def test_narrator_with_mock_llm(self, sample_global_explanation, sample_metadata):
        """Test narrador con LLM mockeado."""
        narrator = Narrator()
        
        mock_response = json.dumps({
            "executive_summary": "Test summary",
            "technical_explanation": "Test technical",
            "key_insights": ["Insight 1", "Insight 2"],
            "caveats": ["Caveat 1"],
            "recommendations": ["Rec 1"],
        })
        
        with patch.object(narrator.llm_gateway, 'complete', return_value=mock_response):
            narration = narrator.narrate(
                explanation=sample_global_explanation,
                dataset_metadata=sample_metadata["dataset"],
                model_metadata=sample_metadata["model"],
            )
        
        assert narration["executive_summary"] == "Test summary"
        assert len(narration["key_insights"]) == 2

    def test_narrator_stats(self, sample_global_explanation, sample_metadata):
        """Test estadísticas del narrador."""
        narrator = Narrator()
        
        with patch.object(narrator.llm_gateway, 'complete', side_effect=Exception("No API key")):
            narrator.narrate(
                explanation=sample_global_explanation,
                dataset_metadata=sample_metadata["dataset"],
                model_metadata=sample_metadata["model"],
            )
        
        stats = narrator.get_stats()
        assert "fallbacks" in stats
        assert stats["fallbacks"] >= 1
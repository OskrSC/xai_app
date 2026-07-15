
"""Test de narrativas con LLM mockeado."""
import pytest
from modules.m1.llm_narrator import Narrator
from modules.m1.explanation import Explanation

def test_narrate_with_mock(mock_llm_gateway):
    narrator = Narrator(llm_gateway=mock_llm_gateway)
    exp = Explanation(method="shap", explanation_type="global",
                      feature_names=["a","b"], feature_importances={"a":0.5,"b":0.3})
    result = narrator.narrate(exp, {"name":"test"}, {"type":"model"})
    assert "Mock summary" in result["executive_summary"]

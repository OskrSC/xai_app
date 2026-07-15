
"""Pytest fixtures globales."""
import pytest
import tempfile
import shutil
import gc
from pathlib import Path
from unittest.mock import MagicMock
from core.llm_gateway import LLMGateway

@pytest.fixture
def temp_dir():
    tmp = Path(tempfile.mkdtemp())
    yield tmp
    gc.collect()
    shutil.rmtree(tmp, ignore_errors=True)

@pytest.fixture
def mock_llm_gateway():
    gateway = MagicMock(spec=LLMGateway)
    gateway.complete.return_value = '{"executive_summary": "Mock summary"}'
    return gateway

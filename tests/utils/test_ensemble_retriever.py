import pytest
from unittest.mock import MagicMock, AsyncMock, patch

# Mock langchain_core before importing
import sys
from unittest.mock import Mock

# Create a mock BaseRetriever that supports Pydantic-style initialization
class MockBaseRetriever:
    def __init__(self, **kwargs):
        # Set attributes directly without mocking
        self.__dict__.update(kwargs)

sys.modules['langchain_core'] = Mock()
sys.modules['langchain_core.documents'] = Mock()
sys.modules['langchain_core.documents.Document'] = Mock()
sys.modules['langchain_core.retrievers'] = Mock()
sys.modules['langchain_core.retrievers.BaseRetriever'] = MockBaseRetriever
sys.modules['langchain_core.callbacks'] = Mock()
sys.modules['langchain_core.callbacks.CallbackManagerForRetrieverRun'] = Mock()

# Mock Document class
Document = MagicMock()

from src.utils.ensemble_retriever import EnsembleRetriever



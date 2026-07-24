import pytest
import asyncio
from unittest.mock import MagicMock, AsyncMock, Mock
import sys
import types


# Create a real BaseRetriever stub so EnsembleRetriever remains an actual class
class MockBaseRetriever:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


# Build stub modules that expose the real MockBaseRetriever as BaseRetriever
_lc_retrievers_mod = types.ModuleType('langchain_core.retrievers')
_lc_retrievers_mod.BaseRetriever = MockBaseRetriever
sys.modules['langchain_core'] = types.ModuleType('langchain_core')
sys.modules['langchain_core.documents'] = types.ModuleType('langchain_core.documents')
sys.modules['langchain_core.documents'].Document = object
sys.modules['langchain_core.retrievers'] = _lc_retrievers_mod
_lc_callbacks_mod = types.ModuleType('langchain_core.callbacks')
_lc_callbacks_mod.CallbackManagerForRetrieverRun = object
sys.modules['langchain_core.callbacks'] = _lc_callbacks_mod

from src.utils.ensemble_retriever import EnsembleRetriever


class MockDoc:
    def __init__(self, content):
        self.page_content = content


class MockRetriever:
    def __init__(self, docs):
        self._docs = docs

    def get_relevant_documents(self, query):
        return self._docs

    async def aget_relevant_documents(self, query):
        return self._docs


def _make_ensemble(docs1, docs2, c=None):
    """Construct an EnsembleRetriever directly via __dict__ (bypasses Pydantic)."""
    r1 = MockRetriever(docs1)
    r2 = MockRetriever(docs2)
    obj = object.__new__(EnsembleRetriever)
    obj.__dict__.update(retrievers=[r1, r2], weights=[0.5, 0.5], c=c)
    return obj


class TestEnsembleRetrieverSync:
    def _make_retriever(self, docs1, docs2, c=None):
        return _make_ensemble(docs1, docs2, c=c)

    def test_sync_merges_results(self):
        docs1 = [MockDoc('a'), MockDoc('b')]
        docs2 = [MockDoc('c')]
        retriever = self._make_retriever(docs1, docs2)
        result = retriever._get_relevant_documents('q', run_manager=None)
        assert len(result) == 3
        contents = [d.page_content for d in result]
        assert 'a' in contents and 'b' in contents and 'c' in contents

    def test_sync_truncates_to_c(self):
        docs1 = [MockDoc('a'), MockDoc('b'), MockDoc('c')]
        docs2 = [MockDoc('d'), MockDoc('e')]
        retriever = self._make_retriever(docs1, docs2, c=3)
        result = retriever._get_relevant_documents('q', run_manager=None)
        assert len(result) == 3

    def test_sync_no_c_returns_all(self):
        docs1 = [MockDoc('x')]
        docs2 = [MockDoc('y'), MockDoc('z')]
        retriever = self._make_retriever(docs1, docs2, c=None)
        result = retriever._get_relevant_documents('q', run_manager=None)
        assert len(result) == 3

    def test_sync_empty_retrievers(self):
        retriever = self._make_retriever([], [], c=10)
        result = retriever._get_relevant_documents('q', run_manager=None)
        assert result == []


class TestEnsembleRetrieverAsync:
    def _make_retriever(self, docs1, docs2, c=None):
        return _make_ensemble(docs1, docs2, c=c)

    def _run(self, coro):
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()

    def test_async_merges_results(self):
        docs1 = [MockDoc('a'), MockDoc('b')]
        docs2 = [MockDoc('c')]
        retriever = self._make_retriever(docs1, docs2)
        result = self._run(retriever._aget_relevant_documents('q', run_manager=None))
        assert len(result) == 3

    def test_async_truncates_to_c(self):
        docs1 = [MockDoc('a'), MockDoc('b'), MockDoc('c')]
        docs2 = [MockDoc('d'), MockDoc('e')]
        retriever = self._make_retriever(docs1, docs2, c=2)
        result = self._run(retriever._aget_relevant_documents('q', run_manager=None))
        assert len(result) == 2

    def test_async_no_c_returns_all(self):
        docs1 = [MockDoc('p'), MockDoc('q')]
        docs2 = [MockDoc('r')]
        retriever = self._make_retriever(docs1, docs2, c=None)
        result = self._run(retriever._aget_relevant_documents('q', run_manager=None))
        assert len(result) == 3

    def test_async_empty_retrievers(self):
        retriever = self._make_retriever([], [], c=5)
        result = self._run(retriever._aget_relevant_documents('q', run_manager=None))
        assert result == []

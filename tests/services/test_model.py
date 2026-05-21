import pytest
import asyncio
import json
from unittest.mock import patch, MagicMock, AsyncMock, Mock, call

# Mock langchain_aws before importing the module
import sys
from unittest.mock import MagicMock
sys.modules['langchain_aws'] = MagicMock()
sys.modules['langchain_aws.ChatBedrock'] = MagicMock()
sys.modules['langchain_aws.BedrockEmbeddings'] = MagicMock()
_mock_lc_core = MagicMock()
sys.modules['langchain_core'] = _mock_lc_core
sys.modules['langchain_core.documents'] = MagicMock()
sys.modules['langchain_core.documents.Document'] = MagicMock()
sys.modules['langchain_core.prompts'] = MagicMock()
sys.modules['langchain_core.prompts.chat'] = MagicMock()
sys.modules['langchain_core.output_parsers'] = MagicMock()
sys.modules['langchain_core.output_parsers.StrOutputParser'] = MagicMock()
sys.modules['langchain_core.runnables'] = MagicMock()
sys.modules['langchain_core.runnables.RunnablePassthrough'] = MagicMock()
sys.modules['langchain_core.runnables.RunnableLambda'] = MagicMock()
sys.modules['langchain_core.retrievers'] = MagicMock()
sys.modules['langchain_core.retrievers.BaseRetriever'] = MagicMock()
sys.modules['langchain_core.callbacks'] = MagicMock()
sys.modules['langchain'] = MagicMock()
sys.modules['langchain_community'] = MagicMock()
sys.modules['langchain_community.document_loaders'] = MagicMock()
sys.modules['langchain_community.document_loaders.PyPDFLoader'] = MagicMock()
sys.modules['langchain_community.document_loaders.Docx2txtLoader'] = MagicMock()
sys.modules['langchain_community.vectorstores'] = MagicMock()
sys.modules['langchain_community.vectorstores.OpenSearchVectorSearch'] = MagicMock()
sys.modules['opensearchpy'] = MagicMock()
sys.modules['opensearchpy.OpenSearch'] = MagicMock()
sys.modules['opensearchpy.RequestsHttpConnection'] = MagicMock()

from src.services.model import QueryEngine, RetrievalAugmentedRunner, Chat
import src.utils.prompts as prompts_module


@pytest.fixture(autouse=True)
def patch_aws_and_embeddings():
    with patch('src.services.model.AWSClass') as mock_aws, \
         patch('src.services.model.BedrockEmbeddings') as mock_embed:
        mock_aws.return_value.get_bedrock_client.return_value = Mock()
        yield


@pytest.fixture
def mock_config():
    with patch('src.services.model.config') as cfg:
        cfg.opensearch_host = 'http://localhost:9200'
        cfg.index_name = 'test_index'
        cfg.retrieved_document_size = 10
        yield cfg


@pytest.fixture
def mock_chains():
    with patch('src.services.model.Chains') as mock:
        mock_instance = AsyncMock()
        mock_instance.question_answer = AsyncMock(return_value='Test answer')
        mock.return_value = mock_instance
        yield mock


@pytest.fixture
def mock_redis():
    with patch('src.services.model.RedisHelper') as mock:
        mock_instance = MagicMock()
        mock_instance.get_disabled_conversation.return_value = False
        mock_instance.get_conversation_recent.return_value = []
        mock_instance.add_conversation = MagicMock()
        mock_instance.disable_conversation = MagicMock()
        mock.return_value = mock_instance
        yield mock


class DummyQItem:
    def __init__(self, question, question_type='text', choices=None):
        self.question = question
        self.question_type = question_type
        self.choices = choices


class DummyDoc:
    def __init__(self, content):
        self.page_content = content


# ============================================================================
# QueryEngine Tests
# ============================================================================

class TestQueryEngine:

    def test_queryengine_empty_query_returns_input_mismatch(self, mock_config):
        """Test that empty query returns input mismatch response"""
        qe = QueryEngine(embedding_function=None)
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            res = loop.run_until_complete(qe.query('', ''))
            assert res['status_code'] == 400
            assert res['answer'] == prompts_module.input_mismatch_response
        finally:
            loop.close()
            asyncio.set_event_loop(None)

    def test_queryengine_whitespace_only_query(self, mock_config):
        """Test that whitespace-only query returns input mismatch"""
        qe = QueryEngine(embedding_function=None)
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            res = loop.run_until_complete(qe.query('   \n\t  ', ''))
            assert res['status_code'] == 400
        finally:
            loop.close()
            asyncio.set_event_loop(None)

    def test_queryengine_retrieve_documents(self, mock_config):
        """Test retrieve_documents method"""
        with patch.object(QueryEngine, 'construct_retriever') as mock_construct:
            mock_retriever = AsyncMock()
            mock_retriever.ainvoke = AsyncMock(return_value=[DummyDoc('doc1'), DummyDoc('doc2')])
            mock_construct.return_value = mock_retriever

            qe = QueryEngine(embedding_function=MagicMock())
            loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop)
                docs = loop.run_until_complete(qe.retrieve_documents('test query'))
                assert len(docs) == 2
                mock_retriever.ainvoke.assert_called_once_with('test query')
            finally:
                loop.close()
                asyncio.set_event_loop(None)

    def test_retrieve_documents_prints_duration(self, mock_config, capsys):
        with patch.object(QueryEngine, 'construct_retriever') as mock_construct:
            mock_retriever = AsyncMock()
            mock_retriever.ainvoke = AsyncMock(return_value=[])
            mock_construct.return_value = mock_retriever
            qe = QueryEngine(embedding_function=MagicMock())
            loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop)
                _ = loop.run_until_complete(qe.retrieve_documents('q'))
                captured = capsys.readouterr()
                assert 'Retrieval completed in' in captured.out
            finally:
                loop.close()
                asyncio.set_event_loop(None)


# ============================================================================
# RetrievalAugmentedRunner Tests
# ============================================================================

class TestRetrievalAugmentedRunner:
    """Lines 74-82."""


# ============================================================================
# Chat Tests
# ============================================================================

class TestChat:
    """Lines 84-194."""

    pass

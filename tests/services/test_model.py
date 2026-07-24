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
         patch('src.services.model.BedrockEmbeddings') as mock_embed, \
         patch('src.db.osHelper.AWSClass') as mock_os_aws, \
         patch('src.db.osHelper.OpenSearch') as mock_opensearch:
        # Mock for src.services.model.AWSClass
        mock_aws_instance = Mock()
        mock_aws_instance.get_bedrock_client.return_value = Mock()
        mock_aws_instance.get_awsauth.return_value = ('user', 'pass')
        mock_aws.return_value = mock_aws_instance
        
        # Mock for src.db.osHelper.AWSClass
        mock_os_aws_instance = Mock()
        mock_os_aws_instance.get_awsauth.return_value = ('user', 'pass')
        mock_os_aws.return_value = mock_os_aws_instance
        
        # Mock OpenSearch client
        mock_opensearch.return_value = Mock()
        
        # Mock BedrockEmbeddings
        mock_embed.return_value = Mock()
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

    def test_init_creates_embedding_function(self):
        """RetrievalAugmentedRunner.__init__ sets embedding_function via BedrockEmbeddings."""
        # The autouse fixture already patches AWSClass and BedrockEmbeddings
        # Just instantiate and verify the behavior
        runner = RetrievalAugmentedRunner()
        
        # Verify embedding_function was set
        assert hasattr(runner, 'embedding_function')
        assert runner.embedding_function is not None
# ============================================================================
# Chat Tests
# ============================================================================

class TestChat:
    """Lines 84-194.

    The autouse fixture patch_aws_and_embeddings already patches AWSClass and
    BedrockEmbeddings for every test in this file, so Chat() can be instantiated
    without making real AWS calls.  We additionally patch RedisHelper so Chat.__init__
    doesn't try to connect to a real Redis instance.
    """

    @pytest.fixture
    def chat(self):
        """Return a Chat instance with AWSClass, BedrockEmbeddings, and RedisHelper all mocked."""
        # patch_aws_and_embeddings (autouse) handles AWSClass + BedrockEmbeddings automatically
        with patch('src.services.model.RedisHelper') as mock_r, \
             patch('src.services.model.RetrievalAugmentedRunner') as mock_rar, \
             patch('src.db.osHelper.OpenSearchHelper') as mock_os_helper:
            mock_r.return_value.get_disabled_conversation.return_value = False
            mock_r.return_value.get_conversation_recent.return_value = []
            mock_r.return_value.add_conversation = MagicMock()
            mock_r.return_value.disable_conversation = MagicMock()
            
            mock_rar_instance = Mock()
            mock_rar.return_value = mock_rar_instance
            
            # Mock OpenSearchHelper to prevent OSRetriver creation
            mock_os_helper_instance = Mock()
            mock_os_helper.return_value = mock_os_helper_instance
            
            chat_instance = Chat('u1', 'c1', 'cto')
            chat_instance.redis = mock_r.return_value
            chat_instance.model = mock_rar_instance
            yield chat_instance

    def test_chat_init_sets_attributes(self, chat):
        """Chat.__init__ sets user_id, conversation_id, chat_type."""
        assert chat.user_id == 'u1'
        assert chat.conversation_id == 'c1'
        assert chat.chat_type == 'cto'
        assert chat.memory == ''
        assert chat.error_count == 0

    def test_load_memory_disabled_returns_false(self, chat):
        """load_memory returns False when conversation is disabled."""
        chat.redis.get_disabled_conversation.return_value = True
        result = chat.load_memory()
        assert result is False
        assert chat.memory == ''

    def test_load_memory_enabled_loads_history(self, chat):
        """load_memory returns True and builds memory string from conversation."""
        import json as _json
        chat.redis.get_disabled_conversation.return_value = False
        chat.redis.get_conversation_recent.return_value = [
            _json.dumps({'userMsg': 'hello', 'botMsg': 'hi'})
        ]
        result = chat.load_memory()
        assert result is True
        assert 'Human: hello' in chat.memory
        assert 'Assistant: hi' in chat.memory

    def test_load_memory_with_dict_messages(self, chat):
        """load_memory handles already-parsed dict messages."""
        chat.redis.get_disabled_conversation.return_value = False
        chat.redis.get_conversation_recent.return_value = [
            {'userMsg': 'q', 'botMsg': 'a'}
        ]
        result = chat.load_memory()
        assert result is True
        assert 'Human: q' in chat.memory

    def test_save_memory_calls_redis(self, chat):
        """save_memory calls redis.add_conversation; does not disable when valid."""
        chat.valid = True
        chat.save_memory('question?', 'answer!')
        chat.redis.add_conversation.assert_called_once_with(
            'u1', 'c1', 'question?', 'answer!', 'cto'
        )
        chat.redis.disable_conversation.assert_not_called()

    def test_save_memory_disables_when_not_valid(self, chat):
        """save_memory calls disable_conversation when valid is False."""
        chat.valid = False
        chat.save_memory('q', 'a')
        chat.redis.disable_conversation.assert_called_once()

    def test_converse_disabled_returns_error(self, chat):
        """converse returns 500 error response when conversation is disabled."""
        chat.redis.get_disabled_conversation.return_value = True

        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(chat.converse('hello'))
        finally:
            loop.close()

        assert result['status_code'] == 500
        assert 'No More Service Allowed' in result['answer']

    # def test_converse_calls_model_and_saves(self, chat):
    #     """converse loads memory, calls model, processes response, and saves."""
    #     chat.redis.get_disabled_conversation.return_value = False
    #     chat.redis.get_conversation_recent.return_value = []
    #     chat.model = AsyncMock(return_value={
    #         'answer': 'The answer is 42.',
    #         'context': [],
    #         'question': 'hello',
    #         'status_code': 200
    #     })

    #     loop = asyncio.new_event_loop()
    #     try:
    #         result = loop.run_until_complete(chat.converse('hello', verbose=False))
    #     finally:
    #         loop.close()

    #     assert result['status_code'] == 200
    #     assert 'answer' in result
    #     mock_redis.return_value.add_conversation.assert_called_once()

    def test_process_response_strips_followup_tags(self, chat):
        """process_response removes follow-up XML tags from the answer."""
        res = {
            'answer': 'Good info.<follow up>Some followup</follow up>',
            'context': [],
            'status_code': 200
        }
        result = chat.process_response('q', res)
        assert '<follow' not in result['answer']

    def test_process_response_strips_html_tags(self, chat):
        """process_response removes remaining HTML/XML tags."""
        res = {'answer': '<b>Bold answer</b>', 'context': [], 'status_code': 200}
        result = chat.process_response('q', res)
        assert '<b>' not in result['answer']
        assert 'Bold answer' in result['answer']

    def test_get_response_by_type_empty_question(self, chat):
        """get_response_by_type returns 400 for empty question."""
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(chat.get_response_by_type(DummyQItem('')))
        finally:
            loop.close()

        assert result['status_code'] == 400

    def test_process_docs_gathers_responses(self, chat):
        """process_docs runs get_response_by_type for all questions concurrently."""
        with patch.object(chat, 'get_response_by_type', new=AsyncMock(
            return_value={'answer': 'ok', 'status_code': 200}
        )):
            questions = [DummyQItem('q1'), DummyQItem('q2')]
            loop = asyncio.new_event_loop()
            try:
                results = loop.run_until_complete(chat.process_docs(questions))
            finally:
                loop.close()

        assert len(results) == 2
        assert all(r['status_code'] == 200 for r in results)

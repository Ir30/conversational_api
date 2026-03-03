import pytest
import asyncio
import json
from unittest.mock import patch, MagicMock, AsyncMock, Mock, call

from src.services.model import QueryEngine, RetrievalAugmentedRunner, Chat
import src.utils.prompts as prompts_module


@pytest.fixture(autouse=True)
def patch_aws_and_embeddings():
    # Patch AWSClass and BedrockEmbeddings used in RetrievalAugmentedRunner if instantiated
    with patch('src.services.model.AWSClass') as mock_aws, \
         patch('src.services.model.BedrockEmbeddings') as mock_embed:
        mock_aws.return_value.get_bedrock_client.return_value = Mock()
        yield


@pytest.fixture
def mock_config():
    """Mock configuration"""
    with patch('src.services.model.config') as cfg:
        cfg.opensearch_host = 'http://localhost:9200'
        cfg.index_name = 'test_index'
        cfg.retrieved_document_size = 10
        yield cfg


@pytest.fixture
def mock_chains():
    """Mock Chains class"""
    with patch('src.services.model.Chains') as mock:
        mock_instance = AsyncMock()
        mock_instance.question_answer = AsyncMock(return_value='Test answer')
        mock.return_value = mock_instance
        yield mock


@pytest.fixture
def mock_redis():
    """Mock RedisHelper"""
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
    """Test cases for QueryEngine class"""





    def test_queryengine_empty_query_returns_input_mismatch(self, mock_config):
        """Test that empty query returns input mismatch response"""
        qe = QueryEngine(embedding_function=None)

        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            res = loop.run_until_complete(qe.query('', ''))
            assert res['status_code'] == 400
            assert 'answer' in res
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

    def test_construct_retriever_builds_ensemble(self, mock_config):
        # patch the helper classes to observe parameters
        with patch('src.services.model.OpenSearchHelper') as mock_helper, \
             patch('src.services.model.OSRetriver') as mock_osen, \
             patch('src.services.model.EnsembleRetriever') as mock_ensemble:
            helper_inst = MagicMock()
            helper_inst.os_client.return_value = 'osclient'
            mock_helper.return_value = helper_inst

            bm = MagicMock()
            vec = MagicMock()
            mock_osen.side_effect = [bm, vec]

            qe = QueryEngine(embedding_function='emb')
            retriever = qe.construct_retriever(size=5)

            # EnsembleRetriever called with two retrievers and equal weights
            mock_ensemble.assert_called_once()
            args, kwargs = mock_ensemble.call_args
            assert 'retrievers' in kwargs or len(args) >= 1
            # weights argument present
            assert any('weights' in k for k in kwargs.keys()) or len(args) >= 2
            # returned object is whatever EnsembleRetriever returned
            assert retriever == mock_ensemble.return_value

    def test_queryengine_nonempty_invokes_components(self, mock_config, mock_chains):
        # patch retrieve_documents to return docs
        with patch.object(QueryEngine, 'retrieve_documents', new_callable=AsyncMock) as mock_retrieve:
            mock_retrieve.return_value = ['doc']
            qe = QueryEngine(embedding_function=None)
            loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop)
                res = loop.run_until_complete(qe.query('hello', 'mem', verbose=False))
                assert res['status_code'] == 200
                assert res['answer'] == 'Test answer'
                assert res['context'] == ['doc']
                mock_retrieve.assert_awaited_once_with('hello')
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
        # ensure the print statement in retrieve_documents is executed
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
    """Test cases for RetrievalAugmentedRunner class"""

    @pytest.mark.asyncio
    async def test_runner_calls_queryengine(self, mock_config):
        # patch QueryEngine so that we can inspect its __call__
        with patch('src.services.model.QueryEngine') as mock_qe:
            inst = MagicMock()
            inst.query = AsyncMock(return_value={'answer': 'ok', 'status_code': 200})
            mock_qe.return_value = inst

            runner = RetrievalAugmentedRunner()
            result = await runner('hello', 'mem', verbose=False)
            assert result == {'answer': 'ok', 'status_code': 200}
            mock_qe.assert_called_once_with(runner.embedding_function)
            inst.query.assert_awaited_once_with('hello', 'mem', verbose=False)


# ============================================================================
# Chat Tests
# ============================================================================

class TestChat:
    """Test cases for Chat class"""

    def test_load_memory_when_disabled(self, mock_redis):
        # make redis report conversation disabled
        mock_redis.get_disabled_conversation.return_value = True
        chat = Chat('u', 'c', 't')
        flag = chat.load_memory()
        assert flag is False
        assert chat.memory == ''
        mock_redis.get_disabled_conversation.assert_called_once()

    def test_load_memory_with_history(self, mock_redis):
        # simulate some previous messages
        conv = [json.dumps({'userMsg': 'hi', 'botMsg': 'hello'}),
                json.dumps({'userMsg': 'bye', 'botMsg': 'see you'})]
        mock_redis.get_disabled_conversation.return_value = False
        mock_redis.get_conversation_recent.return_value = conv
        chat = Chat('u', 'c', 't')
        flag = chat.load_memory()
        assert flag is True
        assert 'Human: hi' in chat.memory
        assert 'Assistant: hello' in chat.memory
        assert 'Human: bye' in chat.memory

    def test_save_memory_valid_and_invalid(self, mock_redis):
        chat = Chat('u', 'c', 't')
        # when valid True should not disable
        chat.valid = True
        chat.save_memory('q', 'a')
        mock_redis.add_conversation.assert_called_with('u', 'c', 'q', 'a', 't')
        mock_redis.disable_conversation.assert_not_called()

        # when valid False should disable
        chat.valid = False
        chat.save_memory('q2', 'a2')
        mock_redis.disable_conversation.assert_called_with('u', 'c', 't')

    @pytest.mark.asyncio
    async def test_converse_invalid(self, mock_redis):
        # load_memory returns False
        chat = Chat('u', 'c', 't')
        chat.load_memory = MagicMock(return_value=False)
        result = await chat.converse('xxx', verbose=False)
        assert result['status_code'] == 500
        assert 'No More Service Allowed' in result['answer']

    @pytest.mark.asyncio
    async def test_converse_valid(self, mock_redis):
        chat = Chat('u', 'c', 't')
        chat.load_memory = MagicMock(return_value=True)
        # stub model behavior
        dummy = {'answer': 'hi', 'context': [], 'question': 'q', 'status_code': 200}
        chat.model = AsyncMock(return_value=dummy)
        res = await chat.converse('q', verbose=False)
        assert res == dummy
        mock_redis.add_conversation.assert_called()

    def test_process_response_strips_tags_and_intro(self, mock_redis):
        chat = Chat('u','c','t')
        raw = "Based on the documents, <follow-up> extra </follow-up><b>Answer</b>"
        cleaned = chat.process_response('q', {'answer': raw})['answer']
        assert 'Based on the documents' not in cleaned
        assert '<' not in cleaned and '>' not in cleaned
        assert 'extra' in cleaned or 'Answer' in cleaned

    @pytest.mark.asyncio
    async def test_get_response_by_type_empty(self, mock_redis):
        chat = Chat('u','c','t')
        qitem = DummyQItem('', question_type='text')
        res = await chat.get_response_by_type(qitem)
        assert res['status_code'] == 400
        assert res['answer'] == prompts_module.input_mismatch_response

    @pytest.mark.asyncio
    async def test_get_response_by_type_multiple_choice_match(self, mock_redis):
        chat = Chat('u','c','t')
        qitem = DummyQItem('q', question_type='multiple_choice', choices=['A','B','C'])
        # patch QueryEngine.query to return choice B
        with patch('src.services.model.QueryEngine') as mock_qe:
            inst = MagicMock()
            inst.query = AsyncMock(return_value={'answer': 'B', 'status_code': 200})
            mock_qe.return_value = inst
            res = await chat.get_response_by_type(qitem)
            assert res['answer'] == 'B'
            assert res['choices'] == ['A','B','C']
            assert res['question_type'] == 'multiple_choice'

    @pytest.mark.asyncio
    async def test_get_response_by_type_multiple_choice_no_match(self, mock_redis):
        chat = Chat('u','c','t')
        qitem = DummyQItem('q', question_type='multiple_choice', choices=['A','B'])
        with patch('src.services.model.QueryEngine') as mock_qe:
            inst = MagicMock()
            inst.query = AsyncMock(return_value={'answer': 'notchoice', 'status_code': 200})
            mock_qe.return_value = inst
            res = await chat.get_response_by_type(qitem)
            assert res['answer'] in ['A','B']

    @pytest.mark.asyncio
    async def test_get_response_by_type_text(self, mock_redis):
        chat = Chat('u','c','t')
        qitem = DummyQItem('hello', question_type='text')
        with patch('src.services.model.QueryEngine') as mock_qe:
            inst = MagicMock()
            inst.query = AsyncMock(return_value={'answer': ' raw\n', 'status_code': 200})
            mock_qe.return_value = inst
            res = await chat.get_response_by_type(qitem)
            assert 'raw' in res['answer']
            assert res['question_type'] == 'text'

    @pytest.mark.asyncio
    async def test_process_docs_batches(self, mock_redis):
        chat = Chat('u','c','t')
        items = [DummyQItem('one'), DummyQItem('two')]
        # patch get_response_by_type for assembled responses
        chat.get_response_by_type = AsyncMock(side_effect=[{'answer':'1'}, {'answer':'2'}])
        res = await chat.process_docs(items)
        assert isinstance(res, list)
        assert res[0]['answer'] == '1' and res[1]['answer'] == '2'


# ============================================================================
# Chat Tests
# ============================================================================

class TestChat:
    """Test cases for Chat class"""





































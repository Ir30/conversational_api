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

    def test_init_creates_embedding_function(self, patch_aws_and_embeddings):
        """RetrievalAugmentedRunner.__init__ sets embedding_function via BedrockEmbeddings."""
        # patch_aws_and_embeddings (autouse) already patches AWSClass and BedrockEmbeddings.
        # We access the mocks to verify calls.
        with patch('src.services.model.BedrockEmbeddings') as mock_embed_cls:
            mock_embed_instance = Mock()
            mock_embed_cls.return_value = mock_embed_instance

            runner = RetrievalAugmentedRunner()

            mock_embed_cls.assert_called_once()
            assert runner.embedding_function is mock_embed_instance

    def test_call_delegates_to_query_engine(self, patch_aws_and_embeddings):
        """__call__ creates a QueryEngine and returns its query result."""
        with patch('src.services.model.QueryEngine') as mock_qe_cls:
            mock_qe_instance = Mock()
            mock_qe_instance.query = AsyncMock(return_value={'answer': 'hi', 'status_code': 200})
            mock_qe_cls.return_value = mock_qe_instance

            runner = RetrievalAugmentedRunner()
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(runner('test query', 'memory', verbose=False))
            finally:
                loop.close()

            mock_qe_instance.query.assert_called_once_with('test query', 'memory', False)
            assert result['answer'] == 'hi'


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
    def chat(self, mock_redis):
        """Return a Chat instance with AWSClass, BedrockEmbeddings, and RedisHelper all mocked."""
        # patch_aws_and_embeddings (autouse) handles AWSClass + BedrockEmbeddings.
        # mock_redis (defined in this file) patches src.services.model.RedisHelper.
        return Chat('u1', 'c1', 'cto')

    def test_chat_init_sets_attributes(self, chat):
        """Chat.__init__ sets user_id, conversation_id, chat_type."""
        assert chat.user_id == 'u1'
        assert chat.conversation_id == 'c1'
        assert chat.chat_type == 'cto'
        assert chat.memory == ''
        assert chat.error_count == 0

    def test_load_memory_disabled_returns_false(self, chat, mock_redis):
        """load_memory returns False when conversation is disabled."""
        mock_redis.return_value.get_disabled_conversation.return_value = True
        result = chat.load_memory()
        assert result is False
        assert chat.memory == ''

    def test_load_memory_enabled_loads_history(self, chat, mock_redis):
        """load_memory returns True and builds memory string from conversation."""
        import json as _json
        mock_redis.return_value.get_disabled_conversation.return_value = False
        mock_redis.return_value.get_conversation_recent.return_value = [
            _json.dumps({'userMsg': 'hello', 'botMsg': 'hi'})
        ]
        result = chat.load_memory()
        assert result is True
        assert 'Human: hello' in chat.memory
        assert 'Assistant: hi' in chat.memory

    def test_load_memory_with_dict_messages(self, chat, mock_redis):
        """load_memory handles already-parsed dict messages."""
        mock_redis.return_value.get_disabled_conversation.return_value = False
        mock_redis.return_value.get_conversation_recent.return_value = [
            {'userMsg': 'q', 'botMsg': 'a'}
        ]
        result = chat.load_memory()
        assert result is True
        assert 'Human: q' in chat.memory

    def test_save_memory_calls_redis(self, chat, mock_redis):
        """save_memory calls redis.add_conversation with knowledge_base if provided."""
        chat.valid = True
        kb_data = [{"filename": "test.pdf", "s3_path": "path/to/test.pdf"}]
        chat.save_memory('question?', 'answer!', knowledge_base=kb_data)
        mock_redis.return_value.add_conversation.assert_called_once_with(
            'u1', 'c1', 'question?', 'answer!', 'cto', knowledge_base=kb_data
        )
        mock_redis.return_value.disable_conversation.assert_not_called()

    def test_save_memory_without_knowledge_base(self, chat, mock_redis):
        """save_memory calls redis.add_conversation without knowledge_base if not provided."""
        chat.valid = True
        chat.save_memory('question?', 'answer!')
        mock_redis.return_value.add_conversation.assert_called_once_with(
            'u1', 'c1', 'question?', 'answer!', 'cto', knowledge_base=None
        )
        mock_redis.return_value.disable_conversation.assert_not_called()

    def test_save_memory_disables_when_not_valid(self, chat, mock_redis):
        """save_memory calls disable_conversation when valid is False."""
        chat.valid = False
        chat.save_memory('q', 'a')
        mock_redis.return_value.disable_conversation.assert_called_once()

    def test_converse_disabled_returns_error(self, chat, mock_redis):
        """converse returns 500 error response when conversation is disabled."""
        mock_redis.return_value.get_disabled_conversation.return_value = True

        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(chat.converse('hello'))
        finally:
            loop.close()

        assert result['status_code'] == 500
        assert 'No More Service Allowed' in result['answer']

    def test_converse_calls_model_and_saves(self, chat, mock_redis):
        """converse loads memory, calls model, processes response, and saves with knowledge_base."""
        mock_redis.return_value.get_disabled_conversation.return_value = False
        mock_redis.return_value.get_conversation_recent.return_value = []
        kb_metadata = [{"filename": "https://wiki.example.com/page", "s3_path": "path/doc"}]
        chat.model = AsyncMock(return_value={
            'answer': 'The answer is 42.',
            'context': [],
            'question': 'hello',
            'knowledge_base': kb_metadata,
            'status_code': 200
        })

        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(chat.converse('hello', verbose=False))
        finally:
            loop.close()

        assert result['status_code'] == 200
        assert 'answer' in result
        # Verify add_conversation was called with knowledge_base
        call_args = mock_redis.return_value.add_conversation.call_args
        assert call_args[1]['knowledge_base'] == kb_metadata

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

    def test_get_response_by_type_text(self, chat):
        """get_response_by_type delegates text questions to QueryEngine.query."""
        with patch('src.services.model.QueryEngine') as mock_qe:
            mock_qe_inst = Mock()
            mock_qe_inst.query = AsyncMock(return_value={
                'answer': 'Result text', 'context': [], 'status_code': 200
            })
            mock_qe.return_value = mock_qe_inst

            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(
                    chat.get_response_by_type(DummyQItem('What is AI?', 'text'))
                )
            finally:
                loop.close()

        assert result['status_code'] == 200
        assert result['question_type'] == 'text'

    def test_get_response_by_type_multiple_choice(self, chat):
        """get_response_by_type handles multiple_choice and matches to choices."""
        with patch('src.services.model.QueryEngine') as mock_qe:
            mock_qe_inst = Mock()
            mock_qe_inst.query = AsyncMock(return_value={
                'answer': 'Option A', 'context': [], 'status_code': 200
            })
            mock_qe.return_value = mock_qe_inst

            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(
                    chat.get_response_by_type(
                        DummyQItem('Pick one?', 'multiple_choice', choices=['Option A', 'Option B'])
                    )
                )
            finally:
                loop.close()

        assert result['question_type'] == 'multiple_choice'
        assert result['answer'] == 'Option A'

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


# ============================================================================
# QueryEngine Citation and KB Metadata Tests
# ============================================================================

class TestQueryEngineCitationsAndKBMetadata:
    """Test citation injection and KB metadata extraction in QueryEngine.query()"""

    def test_query_returns_kb_metadata_when_docs_available(self, mock_config, mock_chains):
        """Test that query returns knowledge_base field when source docs are available"""
        mock_doc = Mock()
        mock_doc.page_content = "Test content"
        mock_doc.metadata = {'filename': 'test.pdf', 'source': 's3://bucket/test.pdf'}

        with patch.object(QueryEngine, 'construct_retriever') as mock_construct, \
             patch('src.services.model.sort_by_relevance_score', return_value=[mock_doc]), \
             patch('src.services.model.filter_by_faithfulness', return_value=[mock_doc]), \
             patch('src.services.model.extract_kb_metadata', return_value=[
                 {'s3_path': 's3://bucket/test.pdf', 'filename': 'test.pdf'}
             ]):
            
            mock_retriever = AsyncMock()
            mock_retriever.ainvoke = AsyncMock(return_value=[mock_doc])
            mock_construct.return_value = mock_retriever

            qe = QueryEngine(embedding_function=MagicMock())
            loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop)
                result = loop.run_until_complete(qe.query('test query', ''))
                
                assert result['status_code'] == 200
                assert 'knowledge_base' in result
                assert result['knowledge_base'] is not None
                assert len(result['knowledge_base']) == 1
            finally:
                loop.close()
                asyncio.set_event_loop(None)

    def test_query_returns_none_kb_metadata_when_no_docs(self, mock_config, mock_chains):
        """Test that query returns None for knowledge_base when no source docs available"""
        with patch.object(QueryEngine, 'construct_retriever') as mock_construct, \
             patch('src.services.model.sort_by_relevance_score', return_value=[]), \
             patch('src.services.model.filter_by_faithfulness', return_value=[]), \
             patch('src.services.model.extract_kb_metadata', return_value=None):
            
            mock_retriever = AsyncMock()
            mock_retriever.ainvoke = AsyncMock(return_value=[])
            mock_construct.return_value = mock_retriever

            qe = QueryEngine(embedding_function=MagicMock())
            loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop)
                result = loop.run_until_complete(qe.query('test query', ''))
                
                assert result['status_code'] == 200
                assert 'knowledge_base' in result
                assert result['knowledge_base'] is None
            finally:
                loop.close()
                asyncio.set_event_loop(None)

    def test_query_applies_citations_when_kb_metadata_available(self, mock_config, mock_chains):
        """Test that query applies citations to answer when KB metadata is available (wiki docs only)"""
        # Use a wiki document so it passes the wiki filter
        mock_doc = Mock()
        mock_doc.page_content = "Test content"
        mock_doc.metadata = {
            'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/12345',
            'source': 's3://bucket/test.pdf'
        }
        kb_metadata = [{'s3_path': 's3://bucket/test.pdf', 'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/12345'}]

        with patch.object(QueryEngine, 'construct_retriever') as mock_construct, \
             patch('src.services.model.sort_by_relevance_score', return_value=[mock_doc]), \
             patch('src.services.model.filter_by_faithfulness', return_value=[mock_doc]), \
             patch('src.services.model.extract_kb_metadata', return_value=kb_metadata), \
             patch('src.services.model.filter_to_wiki_documents', return_value=[mock_doc]) as mock_filter_wiki, \
             patch('src.services.model.inject_citations', new_callable=AsyncMock, return_value='Answer with [1] citations') as mock_inject:
            
            mock_retriever = AsyncMock()
            mock_retriever.ainvoke = AsyncMock(return_value=[mock_doc])
            mock_construct.return_value = mock_retriever

            qe = QueryEngine(embedding_function=MagicMock())
            loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop)
                result = loop.run_until_complete(qe.query('test query', ''))
                
                assert result['status_code'] == 200
                # inject_citations should be called when KB metadata is available and wiki docs exist
                mock_inject.assert_called_once()
                assert result['answer'] == 'Answer with [1] citations'
                assert result['knowledge_base'] == kb_metadata
            finally:
                loop.close()
                asyncio.set_event_loop(None)

    def test_query_filters_to_wiki_only_metadata(self, mock_config, mock_chains):
        """Test that query calls extract_kb_metadata with wiki_only=True for chat endpoint"""
        mock_wiki_doc = Mock()
        mock_wiki_doc.page_content = "Wiki content"
        mock_wiki_doc.metadata = {
            'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/12345',
            'source': 's3://bucket/wiki.html'
        }
        mock_policy_doc = Mock()
        mock_policy_doc.page_content = "Policy content"
        mock_policy_doc.metadata = {
            'filename': 'Mobile Device Policy.docx',
            'source': 's3://bucket/policy.docx'
        }
        
        # Mock extract_kb_metadata to verify it's called with wiki_only=True
        with patch.object(QueryEngine, 'construct_retriever') as mock_construct, \
             patch('src.services.model.sort_by_relevance_score', return_value=[mock_wiki_doc, mock_policy_doc]), \
             patch('src.services.model.filter_by_faithfulness', return_value=[mock_wiki_doc, mock_policy_doc]), \
             patch('src.services.model.extract_kb_metadata', return_value=[
                 {'s3_path': 's3://bucket/wiki.html', 'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/12345'}
             ]) as mock_extract_kb, \
             patch('src.services.model.inject_citations', new_callable=AsyncMock, return_value='Answer with citations') as mock_inject:
            
            mock_retriever = AsyncMock()
            mock_retriever.ainvoke = AsyncMock(return_value=[mock_wiki_doc, mock_policy_doc])
            mock_construct.return_value = mock_retriever

            qe = QueryEngine(embedding_function=MagicMock())
            loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop)
                result = loop.run_until_complete(qe.query('test query', ''))
                
                assert result['status_code'] == 200
                # Verify extract_kb_metadata was called with wiki_only=True
                mock_extract_kb.assert_called_once()
                call_kwargs = mock_extract_kb.call_args[1] if mock_extract_kb.call_args[1] else {}
                assert 'wiki_only' in mock_extract_kb.call_args[0] or 'wiki_only' in call_kwargs
                # inject_citations should be called when KB metadata is available
                mock_inject.assert_called_once()
                assert result['knowledge_base'] is not None
            finally:
                loop.close()
                asyncio.set_event_loop(None)

    def test_query_handles_citation_injection_error(self, mock_config, mock_chains):
        """Test that query gracefully handles errors in citation injection"""
        mock_doc = Mock()
        mock_doc.page_content = "Test content"
        mock_doc.metadata = {'filename': 'test.pdf', 'source': 's3://bucket/test.pdf'}
        kb_metadata = [{'s3_path': 's3://bucket/test.pdf', 'filename': 'test.pdf'}]

        with patch.object(QueryEngine, 'construct_retriever') as mock_construct, \
             patch('src.services.model.sort_by_relevance_score', return_value=[mock_doc]), \
             patch('src.services.model.filter_by_faithfulness', return_value=[mock_doc]), \
             patch('src.services.model.extract_kb_metadata', return_value=kb_metadata), \
             patch('src.services.model.inject_citations', new_callable=AsyncMock, 
                   side_effect=Exception("Citation error")):
            
            mock_retriever = AsyncMock()
            mock_retriever.ainvoke = AsyncMock(return_value=[mock_doc])
            mock_construct.return_value = mock_retriever

            qe = QueryEngine(embedding_function=MagicMock())
            loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop)
                result = loop.run_until_complete(qe.query('test query', ''))
                
                # Even if citation fails, the query should succeed and return the original answer
                assert result['status_code'] == 200
                assert 'answer' in result
                assert result['knowledge_base'] == kb_metadata
            finally:
                loop.close()
                asyncio.set_event_loop(None)

    def test_query_no_citations_when_all_docs_filtered_by_wiki_only(self, mock_config, mock_chains):
        """Test that inject_citations not called when wiki_only filters all docs to None"""
        # Non-wiki document
        mock_policy_doc = Mock()
        mock_policy_doc.page_content = "Policy content"
        mock_policy_doc.metadata = {
            'filename': 'Mobile Device Policy.docx',
            'source': 's3://bucket/policy.docx'
        }

        with patch.object(QueryEngine, 'construct_retriever') as mock_construct, \
             patch('src.services.model.sort_by_relevance_score', return_value=[mock_policy_doc]), \
             patch('src.services.model.filter_by_faithfulness', return_value=[mock_policy_doc]), \
             patch('src.services.model.extract_kb_metadata', return_value=None) as mock_extract_kb, \
             patch('src.services.model.inject_citations', new_callable=AsyncMock) as mock_inject:
            
            mock_retriever = AsyncMock()
            mock_retriever.ainvoke = AsyncMock(return_value=[mock_policy_doc])
            mock_construct.return_value = mock_retriever

            qe = QueryEngine(embedding_function=MagicMock())
            loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop)
                result = loop.run_until_complete(qe.query('test query', ''))
                
                assert result['status_code'] == 200
                # inject_citations should NOT be called when kb_metadata is None (wiki_only filtering)
                mock_inject.assert_not_called()
                assert result['knowledge_base'] is None
            finally:
                loop.close()
                asyncio.set_event_loop(None)

    def test_query_kb_metadata_deduplication(self, mock_config, mock_chains):
        """Test that query returns deduplicated KB metadata when duplicates exist"""
        # Two wiki docs with same s3_path (duplicates)
        mock_wiki_doc1 = Mock()
        mock_wiki_doc1.page_content = "Wiki content 1"
        mock_wiki_doc1.metadata = {
            'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/111',
            'source': 's3://bucket/wiki1.html'
        }
        mock_wiki_doc2 = Mock()
        mock_wiki_doc2.page_content = "Wiki content 1 again"  # Same page, retrieved twice
        mock_wiki_doc2.metadata = {
            'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/111',
            'source': 's3://bucket/wiki1.html'  # Exact duplicate
        }

        # Simulating deduplication result
        kb_metadata_deduped = [
            {'s3_path': 's3://bucket/wiki1.html', 'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/111'}
        ]

        with patch.object(QueryEngine, 'construct_retriever') as mock_construct, \
             patch('src.services.model.sort_by_relevance_score', return_value=[mock_wiki_doc1, mock_wiki_doc2]), \
             patch('src.services.model.filter_by_faithfulness', return_value=[mock_wiki_doc1, mock_wiki_doc2]), \
             patch('src.services.model.extract_kb_metadata', return_value=kb_metadata_deduped) as mock_extract_kb, \
             patch('src.services.model.inject_citations', new_callable=AsyncMock, return_value='Answer') as mock_inject:
            
            mock_retriever = AsyncMock()
            mock_retriever.ainvoke = AsyncMock(return_value=[mock_wiki_doc1, mock_wiki_doc2])
            mock_construct.return_value = mock_retriever

            qe = QueryEngine(embedding_function=MagicMock())
            loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop)
                result = loop.run_until_complete(qe.query('test query', ''))
                
                assert result['status_code'] == 200
                # Should return deduplicated metadata (1 entry, not 2)
                assert result['knowledge_base'] == kb_metadata_deduped
                assert len(result['knowledge_base']) == 1
                mock_inject.assert_called_once()
            finally:
                loop.close()
                asyncio.set_event_loop(None)

def make_uninitialized_chat():
    chat = Chat.__new__(Chat)
    chat.memory = ''
    chat.user_id = 'coverage-user'
    chat.conversation_id = 'coverage-conversation'
    chat.chat_type = 'cto'
    chat.model = MagicMock(embedding_function=MagicMock())
    return chat


def test_construct_retriever_builds_hybrid_retrievers(mock_config):
    client = Mock()
    with patch('src.services.model.OpenSearchHelper') as helper_class, \
         patch('src.services.model.OSRetriver') as retriever_class, \
         patch('src.services.model.EnsembleRetriever') as ensemble_class:
        helper_class.return_value.os_client.return_value = client

        result = QueryEngine(MagicMock()).construct_retriever(size=7)

    assert result is ensemble_class.return_value
    assert helper_class.return_value.os_client.called
    assert retriever_class.call_count == 2
    assert ensemble_class.call_args.kwargs['weights'] == [0.5, 0.5]
    assert ensemble_class.call_args.kwargs['c'] == 60


def test_query_returns_cited_answer_and_updates_metadata():
    document = Mock()
    document.metadata = {
        'filename': 'https://example.atlassian.net/wiki/page/1',
        'source': 's3://bucket/wiki.html',
    }
    metadata = [{'filename': 'wiki page'}]
    engine = QueryEngine(MagicMock())
    engine.retrieve_documents = AsyncMock(return_value=[document])

    with patch('src.services.model.Chains') as chains, \
         patch('src.services.model.sort_by_relevance_score', return_value=[document]), \
         patch('src.services.model.filter_by_faithfulness', return_value=[document]), \
         patch('src.services.model.extract_kb_metadata', return_value=metadata), \
         patch('src.services.model.filter_to_wiki_documents', return_value=[document]), \
         patch('src.services.model.inject_citations', new_callable=AsyncMock, return_value='Cited answer') as inject:
        chains.return_value.question_answer = AsyncMock(return_value='Original answer')

        result = asyncio.run(engine.query('question', 'prior memory', verbose=False))

    assert result['answer'] == 'Cited answer'
    assert result['knowledge_base'] == metadata
    assert result['status_code'] == 200
    chains.return_value.question_answer.assert_awaited_once_with(
        retriver_docs=[document],
        question='question',
        memory='prior memory\nHuman: question\n',
        verbose=False,
    )
    inject.assert_awaited_once_with('question', 'Original answer', [document])


def test_query_keeps_answer_when_metadata_extraction_fails():
    document = Mock()
    engine = QueryEngine(MagicMock())
    engine.retrieve_documents = AsyncMock(return_value=[document])

    with patch('src.services.model.Chains') as chains, \
         patch('src.services.model.sort_by_relevance_score', side_effect=ValueError('bad metadata')):
        chains.return_value.question_answer = AsyncMock(return_value='Original answer')

        result = asyncio.run(engine.query('question', ''))

    assert result['answer'] == 'Original answer'
    assert result['knowledge_base'] is None
    assert result['status_code'] == 200


def test_query_keeps_answer_when_citation_injection_fails():
    document = Mock()
    engine = QueryEngine(MagicMock())
    engine.retrieve_documents = AsyncMock(return_value=[document])

    with patch('src.services.model.Chains') as chains, \
         patch('src.services.model.sort_by_relevance_score', return_value=[document]), \
         patch('src.services.model.filter_by_faithfulness', return_value=[document]), \
         patch('src.services.model.extract_kb_metadata', return_value=[{'filename': 'wiki'}]), \
         patch('src.services.model.inject_citations', new_callable=AsyncMock, side_effect=RuntimeError('failed')):
        chains.return_value.question_answer = AsyncMock(return_value='Original answer')

        result = asyncio.run(engine.query('question', ''))

    assert result['answer'] == 'Original answer'
    assert result['knowledge_base'] == [{'filename': 'wiki'}]


def test_chat_load_memory_and_save_memory_without_external_services():
    chat = make_uninitialized_chat()
    chat.redis = MagicMock()
    chat.redis.get_disabled_conversation.return_value = False
    chat.redis.get_conversation_recent.return_value = [
        json.dumps({'userMsg': 'first', 'botMsg': 'reply'}),
        {'userMsg': 'second', 'botMsg': 'answer'},
    ]

    assert chat.load_memory() is True
    assert 'Human: first\nAssistant: reply' in chat.memory
    assert 'Human: second\nAssistant: answer' in chat.memory

    chat.valid = False
    chat.save_memory('question', 'answer')
    chat.redis.add_conversation.assert_called_once_with(
        'coverage-user', 'coverage-conversation', 'question', 'answer', 'cto',
        knowledge_base=None,
    )
    chat.redis.disable_conversation.assert_called_once_with(
        'coverage-user', 'coverage-conversation', 'cto'
    )


def test_chat_load_memory_returns_false_for_disabled_conversation():
    chat = make_uninitialized_chat()
    chat.redis = MagicMock()
    chat.redis.get_disabled_conversation.return_value = True

    assert chat.load_memory() is False
    chat.redis.get_conversation_recent.assert_not_called()


def test_chat_converse_processes_and_saves_valid_response():
    chat = make_uninitialized_chat()
    chat.load_memory = Mock(return_value=True)
    chat.model = AsyncMock(return_value={
        'answer': 'Based on the documents,\nA claim.<follow up></follow up>',
        'status_code': 200,
    })
    chat.save_memory = Mock()

    result = asyncio.run(chat.converse('question', verbose=False))

    assert result['answer'] == 'A claim.'
    chat.model.assert_awaited_once_with(query='question', memory='', verbose=False)
    chat.save_memory.assert_called_once_with('question', 'A claim.', knowledge_base=None)


@pytest.mark.parametrize(
    'answer, expected',
    [
        ('Option A', 'Option A'),
        ('I recommend Option B.', 'Option B'),
        ('No match', 'Option A'),
    ],
)
def test_get_response_by_type_matches_or_defaults_multiple_choice(answer, expected):
    chat = make_uninitialized_chat()
    with patch('src.services.model.QueryEngine') as query_engine:
        query_engine.return_value.query = AsyncMock(return_value={
            'answer': answer,
            'status_code': 200,
        })

        result = asyncio.run(chat.get_response_by_type(
            DummyQItem('Pick one?', 'multiple_choice', ['Option A', 'Option B'])
        ))

    assert result['answer'] == expected
    assert result['question_type'] == 'multiple_choice'


def test_get_response_by_type_returns_text_response():
    chat = make_uninitialized_chat()
    with patch('src.services.model.QueryEngine') as query_engine:
        query_engine.return_value.query = AsyncMock(return_value={
            'answer': '<b>Text response</b>',
            'status_code': 200,
        })

        result = asyncio.run(chat.get_response_by_type(DummyQItem('Question?')))

    assert result['answer'] == 'Text response'
    assert result['question_type'] == 'text'
    assert result['status_code'] == 200


def test_process_docs_returns_gathered_responses():
    chat = make_uninitialized_chat()
    chat.get_response_by_type = AsyncMock(side_effect=[{'answer': 'one'}, {'answer': 'two'}])

    results = asyncio.run(chat.process_docs([DummyQItem('one'), DummyQItem('two')]))

    assert results == [{'answer': 'one'}, {'answer': 'two'}]
class TestQueryEngineClarificationMetadata:
    def test_query_excludes_kb_for_needs_clarification(self, mock_config, mock_chains):
        """Test that query returns None for knowledge_base when answer is NEEDS_CLARIFICATION"""
        mock_doc = Mock()
        mock_doc.page_content = "Test content"
        mock_doc.metadata = {
            'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/12345',
            'source': 's3://bucket/test.pdf'
        }
        kb_metadata = [{'s3_path': 's3://bucket/test.pdf', 'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/12345'}]

        with patch.object(QueryEngine, 'construct_retriever') as mock_construct, \
             patch('src.services.model.sort_by_relevance_score', return_value=[mock_doc]), \
             patch('src.services.model.filter_by_faithfulness', return_value=[mock_doc]), \
             patch('src.services.model.extract_kb_metadata', return_value=kb_metadata), \
             patch('src.services.model.filter_to_wiki_documents', return_value=[mock_doc]), \
             patch('src.utils.citations.ChatBedrock') as chat_bedrock:
            
            # Mock Chains to return NEEDS_CLARIFICATION response
            mock_chains.return_value.question_answer = AsyncMock(
                return_value="NEEDS_CLARIFICATION\nCould you please clarify what references you're looking for?"
            )
            
            mock_retriever = AsyncMock()
            mock_retriever.ainvoke = AsyncMock(return_value=[mock_doc])
            mock_construct.return_value = mock_retriever

            qe = QueryEngine(embedding_function=MagicMock())
            loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop)
                result = loop.run_until_complete(qe.query('test query', ''))
                
                assert result['status_code'] == 200
                # NEEDS_CLARIFICATION responses should NOT include knowledge_base
                assert result['knowledge_base'] is None
                # The citation helper should return before creating an LLM.
                chat_bedrock.assert_not_called()
                assert 'NEEDS_CLARIFICATION' in result['answer']
            finally:
                loop.close()
                asyncio.set_event_loop(None)

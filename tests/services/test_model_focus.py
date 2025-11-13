import pytest
from unittest.mock import Mock, patch, AsyncMock
import asyncio
from src.services.model import QueryEngine, RetrievalAugmentedRunner, Chat

@pytest.fixture
def mock_config():
    with patch('src.services.model.config') as cfg:
        cfg.retrieved_document_size = 2
        cfg.opensearch_host = 'http://test'
        cfg.index_name = 'test-index'
        yield cfg

@pytest.mark.asyncio
async def test_query_empty_input(mock_config):
    engine = QueryEngine(Mock())
    res = await engine.query('', '')
    assert res['status_code'] == 400
    assert 'answer' in res

# @pytest.mark.asyncio
# async def test_query_valid_flow(mock_config):
#     engine = QueryEngine(Mock())
#     # Patch construct_retriever to return an object with ainvoke
#     fake_retriever = Mock()
#     fake_retriever.ainvoke = AsyncMock(return_value=[Mock(page_content='doc1')])
#     engine.construct_retriever = Mock(return_value=fake_retriever)
#     # Patch Chains.question_answer
#     with patch('src.services.model.Chains') as mock_chains:
#         mock_instance = mock_chains.return_value
#         mock_instance.question_answer = AsyncMock(return_value='the answer')
#         res = await engine.query('hello', '')
#         assert res['status_code'] == 200
#         assert res['answer'] == 'the answer'

# @pytest.mark.asyncio
# async def test_retrieval_augmented_runner_call(mock_config):
#     with patch('src.services.model.AWSClass') as mock_aws, patch('src.services.model.BedrockEmbeddings') as mock_emb:
#         mock_aws.return_value.get_bedrock_client.return_value = Mock()
#         mock_emb.return_value = Mock()
#         runner = RetrievalAugmentedRunner()
#         # Patch inner QueryEngine.query to avoid chaining into other systems
#         with patch('src.services.model.QueryEngine.query', new=AsyncMock(return_value={'answer':'ok','status_code':200,'context':[]})):
#             res = await runner('q','')
#             assert isinstance(res, dict)
#             assert res['answer'] == 'ok'


def test_chat_process_response():
    # simple processing tests for removal of tags and empty lines
    chat = Chat('u','c','t')
    sample = {'answer': 'Based on the documents:\n\n<follow-up> extra </follow-up>\n<p>OK</p>\n'}
    out = chat.process_response('q', sample)
    assert 'Based on the' not in out['answer']
    assert '<' not in out['answer']

# @pytest.mark.asyncio
# async def test_get_response_by_type_text(mock_config):
#     # Create fake qitem
#     class Q:
#         def __init__(self, question):
#             self.question = question
#     q = Q('  hello  ')
#     # Patch QueryEngine.query to return a known structure
#     with patch('src.services.model.QueryEngine.query', new=AsyncMock(return_value={'answer':'resp','status_code':200,'context':[]})):
#         chat = Chat('u','c','t')
#         res = await chat.get_response_by_type(q)
#         assert res['question_type'] == 'text'
#         assert res['status_code'] == 200

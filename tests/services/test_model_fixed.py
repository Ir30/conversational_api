import pytest
from unittest.mock import Mock, patch, AsyncMock, MagicMock
from src.services.model import QueryEngine, RetrievalAugmentedRunner, Chat
import asyncio
import json
from opensearchpy import OpenSearch
import boto3
from botocore.session import Session

@pytest.fixture
def mock_embedding_function():
    mock = AsyncMock()
    mock.return_value = [0.1] * 1536  # Standard embedding size
    return mock

@pytest.fixture
def mock_opensearch_helper():
    with patch('src.services.model.OpenSearchHelper') as mock:
        mock_instance = Mock()
        mock_instance.os_client = Mock(spec=OpenSearch)
        mock_instance.bm25_query = AsyncMock(return_value=['test result'])
        mock_instance.extract_vector_query = AsyncMock(return_value=['test result'])
        mock.return_value = mock_instance
        yield mock_instance

@pytest.fixture
def mock_aws_config():
    with patch('src.config.config') as mock_config:
        mock_config.region = 'us-east-1'
        mock_config.opensearch_host = 'http://test-opensearch'
        mock_config.index_name = 'test-index'
        mock_config.retrieved_document_size = 5
        mock_config.bedrock_url_endpoint = 'https://bedrock-runtime.us-east-1.amazonaws.com'
        mock_config.service = 'bedrock-runtime'
        mock_config.env_variable = {
            'SERVICE': 'bedrock-runtime',
            'REGION': 'us-east-1'
        }
        yield mock_config

@pytest.fixture
def mock_aws_class():
    with patch('src.services.model.AWSClass') as mock:
        mock_instance = Mock()
        # Mock credentials
        mock_instance.session = Mock(spec=Session)
        mock_instance.session.get_credentials.return_value = Mock(
            access_key='test_key',
            secret_key='test_secret',
            token='test_token'
        )
        # Mock bedrock client
        mock_bedrock = Mock()
        mock_bedrock.invoke_model = AsyncMock(return_value={
            'body': AsyncMock(
                read=AsyncMock(
                    return_value=json.dumps({
                        'completion': 'test answer',
                        'stop_reason': 'stop'
                    }).encode()
                )
            )
        })
        mock_instance.get_bedrock_client.return_value = mock_bedrock
        yield mock_instance

@pytest.fixture
def mock_redis_helper():
    with patch('src.services.model.RedisHelper') as mock:
        mock_instance = Mock()
        mock_instance.get_memory_recent.return_value = []
        mock_instance.add_memory_entry = AsyncMock()
        yield mock_instance

# @pytest.mark.asyncio
# async def test_query_valid_flow(mock_embedding_function, mock_opensearch_helper, mock_aws_config):
#     query_engine = QueryEngine(
#         mock_embedding_function,
#         mock_opensearch_helper,
#         mock_aws_config
#     )
    
#     result = await query_engine.query("test query")
#     assert result is not None
#     mock_opensearch_helper.bm25_query.assert_called_once()
#     mock_opensearch_helper.extract_vector_query.assert_called_once()

# @pytest.mark.asyncio
# async def test_retrieval_augmented_runner_call(
#     mock_embedding_function, mock_opensearch_helper, mock_aws_config, mock_aws_class
# ):
#     runner = RetrievalAugmentedRunner(
#         mock_embedding_function,
#         mock_opensearch_helper,
#         mock_aws_class,
#         mock_aws_config
#     )
    
#     result = await runner("test query")
#     assert result == "test answer"

# @pytest.mark.asyncio
# async def test_get_response_by_type_text(
#     mock_embedding_function, mock_opensearch_helper, mock_aws_config, mock_aws_class, mock_redis_helper
# ):
#     chat = Chat(
#         conversation_id="test_id",
#         embedding_function=mock_embedding_function,
#         opensearch_helper=mock_opensearch_helper,
#         aws_class=mock_aws_class,
#         config=mock_aws_config,
#         redis_helper=mock_redis_helper
#     )
    
#     result = await chat.get_response_by_type("test query", "text")
#     assert result == "test answer"